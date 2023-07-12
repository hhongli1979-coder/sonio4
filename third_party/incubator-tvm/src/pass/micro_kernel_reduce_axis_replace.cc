/*!
 * \file micro_kernel_reduce_axis_replace.cc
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

class PrelogueDoubleBufferSimplifier : public IRMutator {
 public:
  explicit PrelogueDoubleBufferSimplifier(Array<Expr> reduce_axis_pair) {
    reduce_axis_pair_ = reduce_axis_pair;
  }

  Stmt Mutate_(const For* op, const Stmt& s) final {
    if (op->loop_var->name_hint.find(".outer") != std::string::npos) {
      inside_double_buffer_ = true;
    }
    Stmt stmt = IRMutator::Mutate_(op, s);
    if (op->loop_var->name_hint.find(".outer") != std::string::npos) {
      inside_double_buffer_ = false;
    }
    return stmt;
  }

  Expr Mutate_(const LT* op, const Expr& e) final {
    auto lt = IRMutator::Mutate_(op, e).as<LT>();
    if (Equal(reduce_axis_pair_[1], lt->b) && need_drop_if_on_reduce_axis_) {
      return make_const(Bool(), true);
    }
    return e;
  }

  Expr Mutate_(const Load* op, const Expr& e) final {
    auto expr = IRMutator::Mutate_(op, e);
    auto load = expr.as<Load>();
    if (load->buffer_var->name_hint == "input_0" ||
        load->buffer_var->name_hint == "input_1") {
      is_backbone_src_ = true;
    }
    return expr;
  }

  Expr Mutate_(const Call* op, const Expr& e) final {
    auto expr = IRMutator::Mutate_(op, e);
    auto call = expr.as<Call>();
    if (call->name == intrinsic::tvm_if_then_else) {
      if (!inside_double_buffer_ && is_backbone_src_) {
        is_backbone_src_ = false;
        need_drop_if_on_reduce_axis_ = true;
        Expr new_cond = call->args[0];
        new_cond = Simplify(IRMutator::Mutate(new_cond));
        need_drop_if_on_reduce_axis_ = false;
        if (Equal(new_cond, make_const(Bool(), true))) {
          return call->args[1];
        }
        return Call::make(call->type, call->name, {new_cond, call->args[1], call->args[2]}, call->call_type);
      }
    }
    return expr;
  }

 private:
  Array<Expr> reduce_axis_pair_;
  bool inside_double_buffer_{false};
  bool is_backbone_src_{false};
  bool need_drop_if_on_reduce_axis_{false};
};

class MicroKernelConvSimpleReplacer : public IRMutator {
 public:
  explicit MicroKernelConvSimpleReplacer(Array<Expr> reduce_axis_pair) {
    reduce_axis_pair_ = reduce_axis_pair;
  }

  Stmt Mutate_(const AttrStmt* op, const Stmt& s) final {
    if (IsStartsWith(op->attr_key, attr::pragma_micro_kernel_reduce_axis_tile)) {
      reduce_axis_tile_ = op->value.as<IntImm>()->value;
      return this->Mutate(op->body);
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const For* op, const Stmt& s) final {
    if (has_replace_) {
      return s;
    }
    has_replace_ = true;

    if (reduce_axis_pair_[0].as<IntImm>()->value % NUM_32 != 0) {
      return For::make(op->loop_var, op->min, Div::make(reduce_axis_pair_[1] + 24, reduce_axis_tile_),
                       op->for_type, op->device_api, op->body);
    } else {
      return For::make(op->loop_var, op->min, Div::make(reduce_axis_pair_[1], reduce_axis_tile_),
                       op->for_type, op->device_api, op->body);
    }
  }

 private:
  Array<Expr> reduce_axis_pair_;
  int reduce_axis_tile_{1};
  bool has_replace_{false};
};

class MicroKernelReduceAxisReplacer : public IRMutator {
 public:
  explicit MicroKernelReduceAxisReplacer(Array<Expr> reduce_axis_pair) {
    reduce_axis_pair_ = reduce_axis_pair;
  }

  Stmt Mutate_(const AttrStmt* op, const Stmt& s) final {
    if (IsStartsWith(op->attr_key, attr::pragma_micro_kernel_reduce_axis_tile)) {
      reduce_axis_tile_ = op->value.as<IntImm>()->value;
      return this->Mutate(op->body);
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const For* op, const Stmt& s) final {
    Stmt stmt = IRMutator::Mutate_(op, s);
    const auto orig_loop = stmt.as<For>();
    if (orig_loop->loop_var->name_hint.find(".outer") != std::string::npos) {
      if (reduce_axis_pair_[0].as<IntImm>()->value % NUM_32 != 0) {
        return For::make(orig_loop->loop_var, orig_loop->min, Div::make(reduce_axis_pair_[1] + 24, reduce_axis_tile_) - 1,
                         orig_loop->for_type, orig_loop->device_api, orig_loop->body);
      } else {
        return For::make(orig_loop->loop_var, orig_loop->min, Div::make(reduce_axis_pair_[1], reduce_axis_tile_) - 1,
                         orig_loop->for_type, orig_loop->device_api, orig_loop->body);
      }
    }
    return stmt;
  }

  Stmt Mutate_(const IfThenElse* op, const Stmt& s) final {
    Stmt stmt = IRMutator::Mutate_(op, s);
    const auto ifstmt = stmt.as<IfThenElse>();
    has_reduce_var_ = false;
    is_less_than_ = false;
    Expr new_cond = this->Mutate(ifstmt->condition);
    if (has_reduce_var_ && is_less_than_) {
      has_reduce_var_ = false;
      is_less_than_ = false;
      return ifstmt->then_case;
    }
    return stmt;
  }

  Expr Mutate_(const Variable* op, const Expr& e) final {
    if (op->name_hint.find(".outer") != std::string::npos) {
      has_reduce_var_ = true;
    }
    return e;
  }

  Expr Mutate_(const LT* op, const Expr& e) final {
    Expr expr = IRMutator::Mutate_(op, e);
    is_less_than_ = true;
    return expr;
  }

 private:
  Array<Expr> reduce_axis_pair_;
  int reduce_axis_tile_{1};
  bool has_reduce_var_{false};
  bool is_less_than_{false};
};

Stmt MicroKernelReduceAxisReplace(Stmt stmt, Array<Expr> reduce_axis_pair, bool need_replace,
                                  bool is_conv_micro, const Map<std::string, NodeRef> &attrs) {
  if (need_replace) {
    if (is_conv_micro) {
      Array<Expr> kernel_size = Downcast<Array<Expr>>(attrs["kernel_size"]);
      int kh = kernel_size[0].as<IntImm>()->value;
      int kw = kernel_size[1].as<IntImm>()->value;
      if (kh != 1 || kw != 1) {
        // double buffering do not change the reduce axis
        stmt = MicroKernelConvSimpleReplacer(reduce_axis_pair).Mutate(stmt);
        return stmt;
      }
    }
    stmt = PrelogueDoubleBufferSimplifier(reduce_axis_pair).Mutate(stmt);
    stmt = MicroKernelReduceAxisReplacer(reduce_axis_pair).Mutate(stmt);
  }
  return stmt;
}

}  // namespace ir
}  // namespace air