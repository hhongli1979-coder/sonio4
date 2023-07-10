/*!
 * \file micro_kernel_rewrite.cc
 */

#include <tvm/arithmetic.h>
#include <tvm/ir.h>
#include <tvm/expr.h>
#include <tvm/operation.h>
#include <tvm/ir_mutator.h>
#include <tvm/ir_visitor.h>
#include <tvm/expr_operator.h>
#include <tvm/ir_pass.h>
#include <string>
#include "ir_util.h"
#include "micro_kernel.h"

namespace air {
namespace ir {

bool IsStartsWith(const std::string &str, const std::string &prefix) {
  if (str.size() < prefix.size()) {
    return false;
  }
  std::string compare = str.substr(0, prefix.size());
  return (compare == prefix);
}

class ReplaceConstantExtentWithSymbolic : public IRMutator {
 public:
  explicit ReplaceConstantExtentWithSymbolic(Array<Array<Expr>> extent_vars) {
    extent_vars_ = extent_vars;
  }

  Expr Mutate_(const LT* op, const Expr& e) final {
    auto lt = IRMutator::Mutate_(op, e).as<LT>();
    if (Equal(extent_vars_[cur_axis_][0], lt->b)) {
      cur_axis_ += 1;
      return LT::make(lt->a, extent_vars_[cur_axis_ - 1][1]);
    }
    return e;
  }

 private:
  // extent variables
  Array<Array<Expr>> extent_vars_;
  int cur_axis_{0};
};

class MicroKernelRewriter : public IRMutator {
 public:
  explicit MicroKernelRewriter(const Map<std::string, Array<Array<Expr>>> &micro_kernel_vars, Array<Expr> w_axis_pair) {
    micro_kernel_vars_ = micro_kernel_vars;
    w_axis_pair_ = w_axis_pair;
  }

  Stmt Mutate_(const AttrStmt* op, const Stmt& s) final {
    if (IsStartsWith(op->attr_key, attr::pragma_micro_kernel_w_axis_tile)) {
      w_axis_tile_ = op->value.as<IntImm>()->value;
      is_conv_micro_ = true;
      return this->Mutate(op->body);
    } else if (op->attr_key == attr::thread_extent) {
      VarExpr var = op->node.as<IterVarNode>()->var;
      std::string name = var.get()->name_hint;
      if (name == "blockIdx.y") {
        blockIdx_y_ = op->value;
      }
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const IfThenElse* op, const Stmt& s) final {
    is_unpad_ = false;
    Stmt stmt = IRMutator::Mutate_(op, s);
    if (is_unpad_) {
      is_unpad_ = false;
      const auto ifstmt = stmt.as<IfThenElse>();
      return IfThenElse::make(
        ReplaceConstantExtentWithSymbolic(micro_kernel_vars_["unpad"]).Mutate(ifstmt->condition),
        ifstmt->then_case);
    }
    return stmt;
  }

  Stmt Mutate_(const Store* op, const Stmt& s) final {
    Stmt stmt = IRMutator::Mutate_(op, s);
    if (const auto store = stmt.as<Store>()) {
      if (store->buffer_var->name_hint == "unpad") {
        is_unpad_ = true;
      }
    }
    return stmt;
  }

  Expr Mutate_(const Load* op, const Expr& e) final {
    Expr expr = IRMutator::Mutate_(op, e);
    auto load = expr.as<Load>();
    if (IsStartsWith(load->buffer_var->name_hint, "input")) {
      global_tensor_ = load->buffer_var->name_hint;
    }
    return expr;
  }

  Expr Mutate_(const Call* op, const Expr& e) final {
    Expr expr = IRMutator::Mutate_(op, e);
    auto call = expr.as<Call>();
    if (call->name == intrinsic::tvm_if_then_else) {
      Expr new_cond = call->args[0];
      new_cond = ReplaceConstantExtentWithSymbolic(micro_kernel_vars_[global_tensor_]).Mutate(new_cond);
      return Call::make(call->type, call->name, {new_cond, call->args[1], call->args[2]}, call->call_type);
    } else if (IsStartsWith(call->name, "input")) {
      global_tensor_ = call->name;
    }
    return expr;
  }

  Expr Mutate_(const Variable* op, const Expr& e) final {
    if (op->name_hint == "blockIdx.y") {
      has_blockIdx_y_ = true;
    }
    return e;
  }

  Expr Mutate_(const Div* op, const Expr& e) final {
    if (!is_conv_micro_) {
      return e;
    }

    Expr expr = IRMutator::Mutate_(op, e);
    auto div = expr.as<Div>();
    auto a = div->a.as<Variable>();
    auto b = div->b.as<IntImm>();
    if (a && b && a->name_hint == "blockIdx.y") {
      return Div::make(div->a * w_axis_tile_, w_axis_pair_[1]);
    }
    return expr;
  }

  Expr Mutate_(const Mod* op, const Expr& e) final {
    if (!is_conv_micro_) {
      return e;
    }

    Expr expr = IRMutator::Mutate_(op, e);
    auto mod = expr.as<Mod>();
    auto a = mod->a.as<Variable>();
    auto b = mod->b.as<IntImm>();
    if (a && b && a->name_hint == "blockIdx.y") {
      has_blockIdx_y_ = false;
      if (Equal(mod->b, blockIdx_y_)) {
        return mod->a;
      } else {
        CHECK(w_axis_pair_[0].as<IntImm>()->value / w_axis_tile_ == mod->b.as<IntImm>()->value)
              << "conv micro-kernel's w tile-out axis should be equal: "
              << w_axis_pair_[0] << " / " << w_axis_tile_ << " = " << mod->b;
        return Mod::make(mod->a, Div::make(w_axis_pair_[1], w_axis_tile_));
      }
    } else if (b && has_blockIdx_y_) {
      has_blockIdx_y_ = false;
      return mod->a;
    }
    return expr;
  }

 private:
  Map<std::string, Array<Array<Expr>>> micro_kernel_vars_;
  std::string global_tensor_;
  int w_axis_tile_{0};
  Array<Expr> w_axis_pair_;
  Expr blockIdx_y_;
  bool has_blockIdx_y_{false};
  bool is_conv_micro_{false};
  bool is_unpad_{false};
};

Stmt MicroKernelRewrite(Stmt stmt, Map<std::string, Array<Array<Expr>>> micro_kernel_vars, Array<Expr> w_axis_pair) {
  stmt = MicroKernelRewriter(micro_kernel_vars, w_axis_pair).Mutate(stmt);
  return stmt;
}

}  // namespace ir
}  // namespace air