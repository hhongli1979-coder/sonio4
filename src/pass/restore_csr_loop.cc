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
#include <pass/storage_access.h>
#include "tvm.h"
#include "build_module.h"
#include "utils.h"


namespace akg {
namespace ir {

class RecordVar : public IRVisitor {
 public:
  void Visit_(const For *op) final {
    if (op->extent.as<Variable>() != nullptr) {
      in_scope_ = true;
    }
    IRVisitor::Visit_(op);
    in_scope_ = false;
  }

  void Visit_(const IfThenElse *op) final {
    if (in_scope_) {
      Visit_(op->condition);
    }
    IRVisitor::Visit_(op);
  }

  void Visit_(const Expr &e) {
    if (auto var = e.as<Variable>()) {
      var_map.Set(var->name_hint, e);
    } else {
      std::vector<Expr> sub_exprs = ExtractSubExprs(e);
      for (auto sub_e: sub_exprs) {
        Visit_(sub_e);
      }
    }
  }

  Map<std::string, Expr> var_map;

 private:
  bool in_scope_{false};
};

class RestoreMaxVar : public IRMutator {
 public:
  explicit RestoreMaxVar(Map<std::string, Expr> var_map) : var_map_(var_map){};
  ~RestoreMaxVar() = default;

  Stmt Mutate_(const For *op, const Stmt &s) final {
    auto stmt = IRMutator::Mutate_(op, s);
    auto new_op = stmt.as<For>();
    if (new_op != nullptr) {
      Expr extent = Mutate_(new_op->extent);
      if (!extent.same_as(new_op->extent)) {
        return For::make(new_op->loop_var, new_op->min, extent, new_op->for_type, new_op->device_api, new_op->body);
      }
    }
    return stmt;
  }

  Expr Mutate_(const Expr &e) {
    if (auto call = e.as<Call>()) return Mutate_(call, e);
    if (auto var = e.as<Variable>()) return Mutate_(var, e);
    if (auto add = e.as<Add>()) return Mutate_(add, e);
    if (auto sub = e.as<Sub>()) return Mutate_(sub, e);
    if (auto mul = e.as<Mul>()) return Mutate_(mul, e);
    if (auto div = e.as<Div>()) return Mutate_(div, e);
    return e;
  }

  Expr Mutate_(const Call *op, const Expr &e) final {
    if (g_csr.count(e) > 0) {
      auto new_expr = g_csr.at(e);
      if (auto new_call = new_expr.as<Call>()) {
        Array<Expr> args;
        for (auto orig_arg: new_call->args) {
          args.push_back(Mutate_(orig_arg));
        }
        return Call::make(
          new_call->type, new_call->name, args, new_call->call_type, new_call->func, new_call->value_index);
      }
    }
    return e;
  }

  Expr Mutate_(const Variable *op, const Expr &e) final {
    for (const auto &it: g_csr) {
      auto var = it.first.as<Variable>();
      if (var != nullptr && var->name_hint == op->name_hint) {
        in_scope_ = true;
        auto new_expr = Mutate_(air::Downcast<Expr>(it.second));
        in_scope_ = false;
        return new_expr;
      }
    }
    if (in_scope_ && var_map_.count(op->name_hint) > 0) {
      return var_map_.at(op->name_hint);
    }
    return e;
  }

  template<typename T>
  Expr Mutate_(const BinaryOpNode<T> *op, const Expr &e) {
    Expr a = Mutate_(op->a);
    Expr b = Mutate_(op->b);
    if (a.same_as(op->a) && b.same_as(op->b)) {
      return e;
    } else {
      return BinaryOpNode<T>::make(a, b);
    }
  }

 private:
  Map<std::string, Expr> var_map_;
  bool in_scope_{false};
};

Stmt RestoreCsrLoop(Stmt stmt) {
  auto record_var = RecordVar();
  record_var.Visit(stmt);
  return RestoreMaxVar(record_var.var_map).Mutate(stmt);
}

}  // namespace ir
}  // namespace akg