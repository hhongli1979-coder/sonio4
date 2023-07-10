/*!
 * \file micro_kernel_substitute.cc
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
#include "build_module.h"

namespace air {
namespace ir {

using namespace akg;

class MicroKernelSubstituter : public IRMutator {
 public:
  explicit MicroKernelSubstituter(Map<Expr, Expr> symbolic_constant_pairs, bool need_unroll) {
    symbolic_constant_pairs_ = symbolic_constant_pairs;
    need_unroll_ = need_unroll;
  }

  Expr Mutate_(const Variable* op, const Expr& e) final {
    for (auto it : symbolic_constant_pairs_) {
      if (it.first.as<Variable>()->name_hint == op->name_hint) {
        return it.second;
      }
    }
    return e;
  }

  Stmt Mutate_(const For* op, const Stmt& s) final {
    Stmt stmt = IRMutator::Mutate_(op, s);
    const auto orig_loop = stmt.as<For>();
    if (orig_loop->loop_var->name_hint.find(".outer") != std::string::npos && need_unroll_) {
      return For::make(orig_loop->loop_var, orig_loop->min, orig_loop->extent,
                       ForType::Unrolled, orig_loop->device_api, orig_loop->body);
    }
    return stmt;
  }

  Stmt Mutate_(const Store* op, const Stmt& s) final {
    Stmt stmt = IRMutator::Mutate_(op, s);
    const auto store = stmt.as<Store>();
    std::string dst_tensor_name = store->buffer_var->name_hint;
    if (dst_tensor_name.find("_shared") == std::string::npos && dst_tensor_name.find("_local") == std::string::npos) {
      // global dst tensor
      buffer_map_.Set(dst_tensor_name, op->buffer_var);
    }
    return stmt;
  }

  Expr Mutate_(const Load* op, const Expr& e) final {
    Expr expr = IRMutator::Mutate_(op, e);
    std::string src_tensor_name = op->buffer_var->name_hint;
    if (src_tensor_name.find("_shared") == std::string::npos && src_tensor_name.find("_local") == std::string::npos) {
      // global input tensor
      buffer_map_.Set(src_tensor_name, op->buffer_var);
    }
    return expr;
  }

  Map<std::string, VarExpr> buffer_map_;
  
 private:
  Map<Expr, Expr> symbolic_constant_pairs_;
  bool need_unroll_{false};
};

air::runtime::Module MicroKernelBind(Stmt stmt, Map<Expr, Expr> symbolic_constant_pairs, bool need_unroll,
                                     std::string kernel_name, Array<NodeRef> buffer_list) {
  MicroKernelSubstituter substituter(symbolic_constant_pairs, need_unroll);
  stmt = substituter.Mutate(stmt);
  stmt = Simplify(stmt);

  Array<NodeRef> arg_list;
  for (auto &b : buffer_list) {
    if (auto buffer = b.as<BufferNode>()) {
      if (IsStartsWith(buffer->name, "input")) {
        arg_list.push_back(BufferNode::make(substituter.buffer_map_[buffer->name], buffer->dtype, buffer->shape,
                           buffer->strides, buffer->elem_offset, buffer->name, buffer->scope, buffer->data_alignment,
                           buffer->offset_factor, buffer->buffer_type));
      } else {
        for (auto &it : substituter.buffer_map_) {
          if (!IsStartsWith(it.first, "input")) {
            arg_list.push_back(BufferNode::make(it.second, buffer->dtype, buffer->shape, buffer->strides, buffer->elem_offset,
                               it.first, buffer->scope, buffer->data_alignment, buffer->offset_factor, buffer->buffer_type));
            break;
          }
        }
      }
    }
  }
  LoweredFunc lowered_func = MakeAPI(stmt, kernel_name, arg_list, 0, true);
  auto build_rst = akg::BuildRstNode::make(lowered_func, kernel_name);
  return akg::BuildToModule(build_rst, "cuda");
}

}  // namespace ir
}  // namespace air