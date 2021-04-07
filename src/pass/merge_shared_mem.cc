/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <tvm/ir.h>
#include <tvm/expr.h>
#include <tvm/operation.h>
#include <tvm/ir_visitor.h>
#include <tvm/ir_mutator.h>
#include <tvm/expr_operator.h>
#include <tvm/ir_pass.h>
#include <runtime/thread_storage_scope.h>

#include <unordered_map>
#include <unordered_set>

#include "ir_pass.h"

namespace akg {
namespace ir {

class SharedMemMatcher : public IRVisitor {
 public:
  struct StmtEntry {
    const Node *stmt;
    int64_t scope_pair_offset{0};
    std::vector<const Variable *> touched;
  };

  struct AllocEntry {
    air::runtime::StorageScope storage_scope;
    size_t level{0};
    const Allocate *alloc{nullptr};
  };
  
  void Visit_(const Allocate *op) final {
    auto it_shared = tensor_scope_.find(op->buffer_var->name_hint);
    if (it_shared != tensor_scope_.end() && it_shared->second == "shared") {
      shared_tensor_.emplace(op->buffer_var->name_hint);
      tensor_bounds_[op->buffer_var->name_hint] = op->extents;
    }
    size_t level = scope_.size();
    const Variable *buf = op->buffer_var.get();
    auto it = alloc_info_.find(buf);
    CHECK(it != alloc_info_.end());
    CHECK(it->second.alloc == nullptr);
    it->second.alloc = op;
    it->second.level = level;
    IRVisitor::Visit_(op);
  }

  void Visit_(const Store *op) final {
    scope_.push_back(StmtEntry());
    IRVisitor::Visit_(op);
    const Variable *buf = op->buffer_var.get();
    auto it = alloc_info_.find(buf);
    if (it != alloc_info_.end() && it->second.alloc) {
      CHECK_LT(it->second.level, scope_.size());
      scope_[it->second.level].touched.push_back(buf);
    }
    StmtEntry e = scope_.back();
    scope_.pop_back();
    if (e.touched.size() != 0) {
      e.stmt = op;
      linear_seq_.push_back(e);
    }
  }

  void Visit_(const Evaluate *op) final {
    scope_.push_back(StmtEntry());
    IRVisitor::Visit_(op);
    StmtEntry e = scope_.back();
    scope_.pop_back();
    if (e.touched.size() != 0) {
      e.stmt = op;
      linear_seq_.push_back(e);
    }
  }

  void Visit_(const Load *op) final {
    IRVisitor::Visit_(op);
    const Variable *buf = op->buffer_var.get();
    auto it = alloc_info_.find(buf);
    if (it != alloc_info_.end() && it->second.alloc) {
      CHECK_LT(it->second.level, scope_.size()) << "Load memory in places other than store";
      scope_[it->second.level].touched.push_back(buf);
    }
  }

  void Visit_(const Call *op) final {
    if (op->is_intrinsic(air::ir::intrinsic::tvm_address_of)) {
      const Load *l = op->args[0].as<Load>();
      this->Visit(l->index);
    } else {
      IRVisitor::Visit_(op);
    }
  }

  void Visit_(const Variable *op) final {
    auto it = alloc_info_.find(op);
    if (it != alloc_info_.end() && it->second.alloc) {
      CHECK_LT(it->second.level, scope_.size()) << " buf = " << op->name_hint;
      scope_[it->second.level].touched.push_back(op);
    }
  }

  template<typename T>
  void VisitNewScope(const T* op) {
    scope_.push_back(StmtEntry());
    StmtEntry e;
    e.stmt = op;
    int64_t begin_index =  static_cast<int64_t>(linear_seq_.size());
    linear_seq_.push_back(e);
    IRVisitor::Visit_(op);
    e.touched = std::move(scope_.back().touched);
    scope_.pop_back();
    int64_t end_index =  static_cast<int64_t>(linear_seq_.size());
    CHECK_GT(end_index, begin_index);
    e.scope_pair_offset = begin_index - end_index;
    linear_seq_.push_back(e);
    CHECK_NE(end_index, 0U);
    linear_seq_[begin_index].scope_pair_offset = end_index - begin_index;
  }

  void Visit_(const AttrStmt* op) final {
    // Only record the outer most thread extent.
    if (op->attr_key == air::ir::attr::thread_extent && !in_thread_env_) {
      in_thread_env_ = true;
      VisitNewScope(op);
      in_thread_env_ = false;
    } else if (op->attr_key == air::ir::attr::extern_scope) {
      VisitNewScope(op);
    } else if (op->attr_key == air::ir::attr::virtual_thread) {
      VisitNewScope(op);
    } else if (op->attr_key == air::ir::attr::storage_scope) {
      const Variable* buf = op->node.as<Variable>();
      alloc_info_[buf].storage_scope = 
          air::runtime::StorageScope::make(op->value.as<StringImm>()->value);
      tensor_scope_[buf->name_hint] = op->value.as<StringImm>()->value;
      IRVisitor::Visit_(op);
    } else if (op->attr_key == air::ir::attr::pragma_tensor_core) {
      tensor_core_on_ = true;
      IRVisitor::Visit_(op);
    } else {
      IRVisitor::Visit_(op);
    }
  }
  void Visit_(const IfThenElse* op) final {
    VisitNewScope(op);
  }

  void Visit_(const For* op) final {
    VisitNewScope(op);
  }

  void Visit_(const AssertStmt* op) final {
    VisitNewScope(op);
  }

  bool Matched() {
    if (!tensor_core_on_) {
      return false;
    }
    LivenessAnalysis(linear_seq_);
    return !trans_tensor_.empty();
  }

  void LivenessAnalysis(const std::vector<StmtEntry> &seq) {
    std::unordered_set<const Variable *> touched;
    for (size_t i = seq.size(); i > 0; --i) {
      const StmtEntry &s = seq[i - 1];
      for (const Variable *buffer : s.touched) {
        if (!touched.count(buffer)) {
          touched.insert(buffer);
          event_map_[s.stmt].push_back(buffer);
        }
      }
    }
    touched.clear();
    int level = 0;
    for (auto it = event_map_.begin(); it != event_map_.end(); ++it) {
      if (it->second.size() > 1) {
        for (size_t i = 0; i < it->second.size(); ++i) {
          if (shared_tensor_.find(it->second[i]->name_hint) != shared_tensor_.end()) {
            same_var_[level].push_back(GetRef<Var>(it->second[i]));
            same_live_[level].push_back(it->second[i]->name_hint);
            auto itstr = same_live_.find(level);
            auto itvar = same_var_.find(level);
            CHECK(itstr != same_live_.end());
            CHECK(itvar != same_var_.end());
            trans_tensor_[it->second[i]->name_hint] = itstr->second[0];
            auto bounds = tensor_bounds_.find(itstr->second[0]);
            CHECK(bounds != tensor_bounds_.end());
            Expr offset = IntImm::make(Int(32), 1);
            for (size_t bd = 0; bd < bounds->second.size(); ++bd) {
              offset = Mul::make(offset, bounds->second[bd]);
            }
            shared_offset_[it->second[i]->name_hint] = offset;
            shared_offset_[itstr->second[0]] = Expr(0);
            trans_var_[it->second[i]->name_hint] = itvar->second[0];

            auto itsrc = tensor_bounds_.find(itstr->second[0]);
            CHECK(itsrc != tensor_bounds_.end());
            Expr tmpsrc = itsrc->second[0];
            for (size_t bd = 1; bd < itsrc->second.size(); ++bd) {
              tmpsrc = tmpsrc * itsrc->second[bd];
            }
            Array<Expr> new_bounds;
            if (it->second[i]->name_hint == itstr->second[0]) {
              new_bounds.push_back(tmpsrc);
            } else {
              auto itdst = tensor_bounds_.find(it->second[i]->name_hint);
              CHECK(itdst != tensor_bounds_.end());
              Expr tmpdst = itdst->second[0];
              for (size_t bd = 1; bd < itdst->second.size(); ++bd) {
                tmpdst = tmpdst * itdst->second[bd];
              }
              new_bounds.push_back(tmpsrc + tmpdst);
            }
            tensor_bounds_[itstr->second[0]] = new_bounds;
          }
        }
        level++;        
      }
    }
  }

  friend class SharedMemRewriter;

 private:
  bool tensor_core_on_{false};
  bool in_thread_env_{false};
  std::vector<StmtEntry> scope_;
  std::vector<StmtEntry> linear_seq_;
  std::unordered_map<const Variable *, AllocEntry> alloc_info_;
  std::unordered_map<const Node *, std::vector<const Variable *>> event_map_;
  std::unordered_map<int, std::vector<std::string>> same_live_;
  std::unordered_map<int, std::vector<Var>> same_var_;
  std::unordered_map<std::string, std::string> trans_tensor_;
  std::unordered_map<std::string, Var> trans_var_;
  std::unordered_map<std::string, Array<Expr>> tensor_bounds_;
  std::unordered_map<std::string, Expr> shared_offset_;
  std::unordered_map<std::string, std::string> tensor_scope_;
  std::unordered_set<std::string> shared_tensor_;
};

class SharedMemRewriter : public IRMutator {
 public:
  explicit SharedMemRewriter(const SharedMemMatcher &sharedmem_matcher)
      : trans_tensor_(sharedmem_matcher.trans_tensor_),
        trans_var_(sharedmem_matcher.trans_var_),
        tensor_bounds_(sharedmem_matcher.tensor_bounds_),
        shared_offset_(sharedmem_matcher.shared_offset_) {}

  Stmt Mutate_(const Store *op, const Stmt &s) final {
    Stmt stmt = IRMutator::Mutate_(op, s);
    op = stmt.as<Store>();
    if (op == nullptr) {
      return stmt;
    }
    auto it = trans_tensor_.find(op->buffer_var->name_hint);
    if (it != trans_tensor_.end() && it->first != it->second) {
      auto itoffset = shared_offset_.find(it->first);
      CHECK(itoffset != shared_offset_.end());
      Expr new_index = op->index + itoffset->second;
      auto itvar = trans_var_.find(op->buffer_var->name_hint);
      CHECK(itvar != trans_var_.end());
      return Store::make(itvar->second, op->value, new_index, op->predicate);
    }
    return stmt;
  }

  Expr Mutate_(const Load *op, const Expr &e) final {
    Expr expr = IRMutator::Mutate_(op, e);
    op = expr.as<Load>();
    auto it = trans_tensor_.find(op->buffer_var->name_hint);
    if (it != trans_tensor_.end() && it->first != it->second) {
      auto itoffset = shared_offset_.find(it->first);
      CHECK(itoffset != shared_offset_.end());
      Expr new_index = op->index + itoffset->second;
      auto itvar = trans_var_.find(op->buffer_var->name_hint);
      CHECK(itvar != trans_var_.end());
      return Load::make(op->type, itvar->second, new_index, op->predicate);
    }
    return expr;
  }

  Expr Mutate_(const Variable *op, const Expr &e) final {
    auto it = trans_tensor_.find(op->name_hint);
    if (it != trans_tensor_.end() && it->first != it->second) {
      return Variable::make(op->type, it->second);
    }
    return e;
  }

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    Stmt stmt = IRMutator::Mutate_(op, s);
    op = stmt.as<AttrStmt>();
    if (op != nullptr && op->attr_key == air::ir::attr::storage_scope) {
      auto it = trans_tensor_.find(op->node.as<Variable>()->name_hint);
      if (it != trans_tensor_.end() && it->first != it->second) {
        return op->body;
      }
    }
    return stmt;
  }

  Stmt Mutate_(const Allocate *op, const Stmt &s) final {
    Stmt stmt = IRMutator::Mutate_(op, s);
    op = stmt.as<Allocate>();
    if (op == nullptr) {
      return stmt;
    }
    auto it = trans_tensor_.find(op->buffer_var->name_hint);
    if (it != trans_tensor_.end()) {
      if (it->first != it->second) {
        return op->body;
      } else {
        auto bd = tensor_bounds_.find(it->second);
        CHECK(bd != tensor_bounds_.end());
        return Allocate::make(op->buffer_var, op->type, bd->second, op->condition,
            op->body, op->new_expr, op->free_function);
      }
    }
    return stmt;
  }

 private:
  std::unordered_map<std::string, std::string> trans_tensor_;
  std::unordered_map<std::string, Var> trans_var_;
  std::unordered_map<std::string, Array<Expr>> tensor_bounds_;
  std::unordered_map<std::string, Expr> shared_offset_;
};

Stmt MergeSharedMem(const Stmt &stmt) {
  SharedMemMatcher sharedmem_matcher;
  sharedmem_matcher.Visit(stmt);
  if (!sharedmem_matcher.Matched()) {
    return stmt;
  }
  return SharedMemRewriter(sharedmem_matcher).Mutate(stmt);
}

} // namespace ir
} // namespace akg
