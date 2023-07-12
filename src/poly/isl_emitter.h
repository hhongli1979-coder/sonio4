/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef POLY_ISL_EMITTER_H_
#define POLY_ISL_EMITTER_H_

#include <tvm/expr.h>
#include <tvm/ir.h>

#include "ir_pass.h"
#include "poly/scop_info.h"
#include "pass/utils.h"
#include "pass/arith_expr_simplify.h"

namespace akg {
namespace ir {
namespace poly {
constexpr int INT_32 = 32;
constexpr int INT_64 = 64;
constexpr int BINARY_FACTOR = 2;
constexpr int EIGHT_BYTES = 8;
constexpr int ONE_ARGS = 1;
constexpr int TWO_ARGS = 2;

bool AOutThanB(std::vector<const Node *> a, std::vector<const Node *> b);
inline Expr DivRoundToZero(const Expr &x, const Expr &y);
int ToSInt(const isl::val &v);
int IslExprToSInt(const isl::ast_expr &e);
using IterMap = std::unordered_map<isl::id, const Variable *, isl::IslIdIslHash>;
using VarMap = std::unordered_map<isl::id, Expr, isl::IslIdIslHash>;
using IslIdSet = std::unordered_set<isl::id, isl::IslIdIslHash>;
class Liveness {
 public:
  std::vector<IslIdSet> must_def_;
  std::vector<IslIdSet> may_def_;
  std::vector<IslIdSet> use_;
  std::vector<IslIdSet> use_with_may_def_;
  std::vector<IslIdSet> out_;
  std::vector<IslIdSet> read_;
  std::vector<IslIdSet> write_;
};
/*!
 * \brief transfer ISL to Halide
 */
class IslEmitter {
 private:
  Expr InterpretMultiargsOp(const isl::ast_expr_op &e);
  Expr InterpretUnaryOp(const isl::ast_expr_op &e);
  Expr InterpretBinaryOp(const isl::ast_expr_op &e);

 public:
  explicit IslEmitter(ScopInfo &info, const NodeInfoRepo &n, const isl::id_list &i)
      : info_(info), node_info_map_(n), iter_names_(i) {}
  virtual ~IslEmitter() = default;

  Expr InterpretOp(const isl::ast_expr_op &e);
  // Interpret isl::ast_expr to Halide Expr
  virtual Expr Interpret(const isl::ast_expr &e);

  // helper functions, which may can be moved into a separated class
  isl::space GetDomainSpace(const isl::id &stmt_id);
  isl::space GetSpace(const isl::id &tensor_id, const Array<Expr> &tensor_index, const isl::id &stmt_id);
  isl::set Domain() const {
    auto iterator_map = node_info_map_.at(node_id_).iterator_map;
    return isl::map::from(iterator_map).range();
  }
  Stmt EmitAccessNode(const std::string &name, const Node *node, const Array<Expr> &tensor_index,
                      const VarMap &var_map_tmp);
  Stmt EmitAccessNodeFromPromoteAcsProvide(isl::id var, const Node *node, Array<Expr> &args);
  Stmt EmitAccessNodeProvide(const Node *node, const VarMap &var_map_tmp, BufferedFootPrintInfo &buffer_fp_info);
  virtual Stmt EmitAccessNodeCall(const Node *node, const VarMap &var_map_tmp, BufferedFootPrintInfo &buffer_fp_info);
  virtual isl::multi_aff TensorAccessMultAff(isl::id &tensor_id, const Array<Expr> &subscripts, const isl::id &stmt_id);
  virtual bool IsTransferStmt();
  virtual bool IsCopyinFromAnotherBand(isl::multi_aff &access);
  virtual Stmt EmitAccessNodeFromPromoteAcsCall(isl::id var, const Node *node, Array<Expr> &args);

  // Virtual emitters for different type node
  virtual Expr EmitLoad(const isl::ast_expr &expr, Type type);
  virtual Stmt Emit(const isl::ast_node &node);
  virtual Stmt EmitFor(const isl::ast_node_for &node);
  virtual Stmt EmitIf(const isl::ast_node_if &node);
  virtual Stmt EmitMark(const isl::ast_node_mark &node);
  virtual Stmt EmitBlock(const isl::ast_node_block &node);
  virtual Stmt EmitRead(const isl::ast_node_user &node);
  virtual Stmt EmitWrite(const isl::ast_node_user &node);
  virtual Stmt EmitCall(const isl::ast_node_user &node);
  virtual Stmt EmitUserStmt(const isl::ast_node_user &node);
  virtual Stmt EmitStmt(const isl::ast_node_user &node);
  virtual Stmt EmitAst(const isl::ast_node &node);
  virtual Stmt EmitUserStmtContent(const Node *node);
  virtual Stmt EmitUserStmtContent(const Provide *provide_node);
  virtual Stmt EmitUserStmtContent(const Evaluate *eva_node);
  virtual Stmt EmitUserStmtContent(const IfThenElse *if_node);
  virtual Stmt EmitUserStmtContent(const For *for_node);
  virtual Stmt EmitUserStmtContent(const Block *block_node);
  virtual Stmt EmitUserStmtContent(const AttrStmt *stmt_node);

  virtual void EmitterPreProcess() {};
  virtual Stmt EmitterPostProcess(Stmt &s);

  // Loop isl iters info
  virtual void PushIter(const Variable *iter);
  virtual void PopIter(const Variable *iter);
  bool FindIter(const Variable *iter) const;
  const Variable *GetIterByName(const std::string &id) const;

  std::unordered_set<isl::id, isl::IslIdIslHash> realize_use_;
  std::unordered_set<isl::id, isl::IslIdIslHash> realize_use_with_may_def_;
  std::unordered_set<isl::id, isl::IslIdIslHash> realize_must_def_;
  std::unordered_set<isl::id, isl::IslIdIslHash> realize_may_def_;
  std::unordered_set<isl::id, isl::IslIdIslHash> realize_out_;
  std::unordered_set<isl::id, isl::IslIdIslHash> global_realize_out_;

  ScopInfo &info_;

  /// Node information map including
  const NodeInfoRepo &node_info_map_;

  /// Loop isl iters list
  isl::id_list iter_names_;
  /// Loop declared halide iters
  std::vector<const Variable *> iters_;

  // current ast node id
  isl::id node_id_;
  // current stmt id
  isl::id stmt_id_;

  VarMap var_map_;

  // emit for ast_node_for
  ForType for_type_{ForType::Serial};

  // emit in if
  std::vector<const Node *> cur_if_list_;
  std::unordered_map<isl::id, std::vector<const Node *>, isl::IslIdIslHash> if_map_;

  // emit in gemm+split statement
  bool is_split_filter_group_{false};
  bool need_skip_{false};
  bool split_need_remove_for_{false};
  Stmt split_stmts_;
};

class ExtractIterfromExpr : public air::ir::IRVisitor {
 public:
  ExtractIterfromExpr() = default;
  ~ExtractIterfromExpr() override = default;
  void Visit_(const Variable *op) final {
    vec_.push_back(op);
    IRVisitor::Visit_(op);
  }

  std::vector<const Variable *> Run(const Expr &expr) {
    IRVisitor::Visit(expr);
    return vec_;
  }

 private:
  std::vector<const Variable *> vec_;
};

class ReplaceLoopVar : public air::ir::IRMutator {
 public:
  explicit ReplaceLoopVar(VarMap v_) : var_map(std::move(v_)) {}
  ~ReplaceLoopVar() override = default;
  Expr Mutate_(const Variable *op, const Expr &e) final {
    for (auto &i : var_map) {
      if (op->name_hint == i.first.get_name()) {
        return i.second;
      }
    }
    return e;
  }

 private:
  VarMap var_map;
};

class RemoveMinusIndex : public air::ir::IRMutator {
 public:
  explicit RemoveMinusIndex() {}
  ~RemoveMinusIndex() override = default;
  Expr Mutate_(const Mod *op, const Expr &e) final {
    auto ret_a = IRMutator::Mutate(op->a);
    auto ret_b = IRMutator::Mutate(op->b);
    ArithExprSimplifier simplifier;
    return simplifier.ModSimplify(ret_a, ret_b);
  }
};

class ReplaceIndexForSplit : public air::ir::IRMutator {
 public:
  explicit ReplaceIndexForSplit(Expr value, std::vector<const Variable *> iters) : value_(std::move(value)), iters_(iters) {}
  ~ReplaceIndexForSplit() override = default;
  Stmt Mutate_(const Provide *op, const Stmt &s) {
    value_ = IRMutator::Mutate(value_);
    Array<Expr> new_args;
    for (auto item : op->args) {
      new_args.push_back(IRMutator::Mutate(item));
    }
    return Provide::make(op->func, op->value_index, value_, new_args);
  }

  Stmt Mutate_(const For *op, const Stmt &s) {
    // we need exchange the loop variable
    if (op->for_type == ForType::Serial) {
      for (const auto &iter : iters_) {
        if (iter->name_hint == op->loop_var->name_hint) {
          iter_map_[iter->name_hint] = VarExpr(GetObjPtr(iter));
          break;
        }
      }
      return IRMutator::Mutate(op->body);
    } else if (op->for_type == ForType::Vectorized) {
      iter_map_[op->loop_var->name_hint] = op->loop_var;
    }
    return IRMutator::Mutate_(op, s);
  }

  Expr Mutate_(const Variable *op, const Expr &e) {
    auto it = iter_map_.find(op->name_hint);
    if (it != iter_map_.end()) {
      return it->second;
    }
    return e;
  }

 private:
  Expr value_;
  std::vector<const Variable *> iters_;
  std::unordered_map<std::string, Expr> iter_map_;
};

}  // namespace poly
}  // namespace ir
}  // namespace akg

#endif  // POLY_ISL_EMITTER_H_
