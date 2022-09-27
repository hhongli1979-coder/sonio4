/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include <dmlc/common.h>
#include <tvm/ir.h>
#include <tvm/expr.h>
#include <tvm/operation.h>
#include <tvm/ir_visitor.h>
#include <tvm/ir_mutator.h>
#include <tvm/expr_operator.h>
#include <tvm/ir_pass.h>
#include <tvm/buffer.h>
#include <tvm/target_info.h>
#include <tvm/build_module.h>
#include <tvm/runtime/device_api.h>

#include <unordered_map>

#include "common/common_util.h"
#include "pass/utils.h"
#include "ir_pass.h"

static constexpr auto GEMM_PACK_A = "pack_a";
static constexpr auto GEMM_PACK_B = "pack_b";
extern std::vector<int64_t> matmul_size;
extern std::vector<std::string> matmul_inputs;

#define INDEX_M (matmul_size.size() - 3)
#define INDEX_N (matmul_size.size() - 2)
#define INDEX_K (matmul_size.size() - 1)
namespace akg {
namespace ir {

constexpr auto REDUCE_PROVIDE = "reduce_provide";
constexpr auto PACKA = "pack_a";
constexpr auto TENSOR_C = "tensor_c";
constexpr auto MAJOR_MATRIX = "major_matrix";
constexpr auto MATRIX_A = "matrix_a";
constexpr auto MATRIX_B = "matrix_b";
constexpr auto COL_MAJOR = "col_major";
constexpr auto ROW_MAJOR = "row_major";
constexpr auto LOCAL = "local";
constexpr auto RowMajorPackB = "RowMajorPackB";
constexpr auto ColMajorPackB = "ColMajorPackB";
constexpr auto RowMajorPackA = "RowMajorPackA";
constexpr auto ColMajorPackA = "ColMajorPackA";
constexpr auto PREPARE_PACK = "prepare_pack";

#define PACKB_TENSOR (matmul_inputs[1] + "_local")

enum GemmMNK { M = 0, N, K };

class ExprUsedVarsVisitor : public IRVisitor {
 public:
  explicit ExprUsedVarsVisitor() {}

  std::vector<const Variable *> Run(Expr e) {
    this->Visit(e);
    return vars_;
  }

 private:
  void Visit_(const Variable *op) { vars_.push_back(op); }
  std::vector<const Variable *> vars_;
};

class ModifyTheLocalOffset : public IRMutator {
 private:
  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if (op->attr_key == REDUCE_PROVIDE) {
      sync_compute_flag_ = true;
      Stmt body = IRMutator::Mutate(op->body);
      sync_compute_flag_ = false;
      return AttrStmt::make(op->node, op->attr_key, op->value, body);
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const Provide *op, const Stmt &s) {
    if (sync_compute_flag_) {
      Stmt stmt = ModifyTheOpIndexOfSync(op, GetFragmentIndex(op->args));
      return stmt;
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const For *op, const Stmt &s) {
    vec_for_vars_.push_back(op);
    Stmt stmt = IRMutator::Mutate_(op, s);
    vec_for_vars_.pop_back();
    return stmt;
  }

  Array<Expr> GetFragmentIndex(const Array<Expr> args) {
    Array<Expr> new_index = args;
    for (auto i = new_index.size() - 1; i >= new_index.size() - 2; --i) {
      auto arg = new_index[i];
      auto used_vars = ExprUsedVarsVisitor().Run(arg);
      Expr e = make_const(Int(32), 0);
      int size = used_vars.size();

      if (size == 0) {
        e = arg;
      } else if (size == 1 && arg.as<Add>() != nullptr) {
        Expr add_a = arg.as<Add>()->a;
        Expr add_b = arg.as<Add>()->b;
        Expr last_var = Expr(GetObjPtr(used_vars[size - 1]));
        e = last_var.same_as(add_a) ? add_b : add_a;
      }

      for (int i = 0; i < size - 1; i++) {
        auto u = used_vars[i];
        Expr temp = Expr(GetObjPtr(u));
        for (int j = i + 1; j < size; j++) {
          temp = Mul::make(temp, FindExtentOfForVar(used_vars[j]));
        }
        e = Add::make(e, temp);
      }
      new_index.Set(i, e);
    }
    return new_index;
  }

  Expr Mutate_(const Call *op, const Expr &e) {
    if (sync_value_mod_) {
      Array<Expr> real_index;
      real_index = GetFragmentIndex(op->args);
      return Call::make(op->type, op->name, real_index, op->call_type, op->func, op->value_index);
    }

    return IRMutator::Mutate_(op, e);
  }

  Stmt ModifyTheOpIndexOfSync(const Provide *op, Array<Expr> real_index) {
    auto value = op->value;
    sync_value_mod_ = true;
    value = this->Mutate(value);
    sync_value_mod_ = false;
    return Provide::make(op->func, op->value_index, value, real_index);
  }

  Expr FindExtentOfForVar(const Variable *var) {
    for (auto &v : vec_for_vars_) {
      if (v->loop_var.get() == var) {
        return v->extent;
      }
    }
    return Expr();
  }

 private:
  std::vector<const For *> vec_for_vars_;
  std::string major_matrix_;
  bool sync_value_mod_{false};
  bool sync_compute_flag_{false};
};

class GemmCompute : public IRMutator {
 public:
  Expr input_1_;
  Expr input_2_;
  Expr compute_;
  Expr matrix_b_;
  Expr matrix_a_;

  std::unordered_map<GemmMNK, int64_t> mnk_size_;
 private:
  bool find_matrix_a_ = false;
  bool find_matrix_b_ = false;
  bool need_pack_{true};
  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if (op->attr_key.find("matrix_b") != std::string::npos) {
      find_matrix_b_ = true;
    }
    if (op->attr_key.find("matrix_a") != std::string::npos) {
      find_matrix_a_ = true;
    }
    if (op->attr_key == PREPARE_PACK) {
      need_pack_ = false;
    }
    if (op->attr_key == TENSOR_C) {
      sync_compute_flag_ = true;
      Stmt body = IRMutator::Mutate(op->body);
      sync_compute_flag_ = false;
      Stmt stmt;
      if (need_pack_) {
        stmt = Evaluate::make(Call::make(Handle(), "SgemmKernel",
                                            {mnk_size_[GemmMNK::M], mnk_size_[GemmMNK::N], mnk_size_[GemmMNK::K],
                                            input_2_, input_1_, compute_, ldc_},
                                            Call::Intrinsic));
      } else {
        stmt = Evaluate::make(Call::make(Handle(), "SgemmKernel",
                                            {mnk_size_[GemmMNK::M], mnk_size_[GemmMNK::N], mnk_size_[GemmMNK::K],
                                            matrix_b_, input_1_, compute_, ldc_},
                                            Call::Intrinsic));
      }
      return stmt;
    } else if (op->attr_key == REDUCE_PROVIDE) {
      AnalyzeComputeInfo(op->body.as<Provide>());
    } else if (op->attr_key.find(MAJOR_MATRIX) != std::string::npos) {
      std::string major_matrix = op->attr_key.find(MAJOR_MATRIX) != std::string::npos ? MATRIX_A : MATRIX_B;
      SetMNKSize(op->attr_key);
      vec_for_matrixs_.clear();
      return IRMutator::Mutate_(op, s);
    }
    return IRMutator::Mutate_(op, s);
  }

  void SetMNKSize(const std::string &attr_key) {
    attrs_key_ = attr_key;
    bool is_matrix_a = attr_key.find(MATRIX_A) != std::string::npos;
    bool is_matrix_b = attr_key.find(MATRIX_B) != std::string::npos;
    bool is_col_major = attr_key.find(COL_MAJOR) != std::string::npos;
    bool is_row_major = attr_key.find(ROW_MAJOR) != std::string::npos;

    int last_pos = static_cast<int>(vec_for_matrixs_.size()) - 1;
    CHECK(last_pos >= 1) << "The gemm operation contains at least two axes";

    if (is_matrix_a && is_row_major) {
      mnk_size_[GemmMNK::N] = vec_for_matrixs_[last_pos - 1];
      mnk_size_[GemmMNK::K] = vec_for_matrixs_[last_pos];
    } else if (is_matrix_a && is_col_major) {
      mnk_size_[GemmMNK::N] = vec_for_matrixs_[last_pos];
      mnk_size_[GemmMNK::K] = vec_for_matrixs_[last_pos - 1];
    } else if (is_matrix_b && is_col_major) {
      mnk_size_[GemmMNK::M] = vec_for_matrixs_[last_pos - 1];
      mnk_size_[GemmMNK::K] = vec_for_matrixs_[last_pos];
    } else if (is_matrix_b && is_row_major) {
      mnk_size_[GemmMNK::M] = vec_for_matrixs_[last_pos];
      mnk_size_[GemmMNK::K] = vec_for_matrixs_[last_pos - 1];
    }
  }

  void AnalyzeComputeInfo(const Provide *op) {
    Expr c_expr = op->value.as<Add>()->a;
    Expr a_expr = op->value.as<Add>()->b.as<Mul>()->a;
    Expr b_expr = op->value.as<Add>()->b.as<Mul>()->b;

    compute_ = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {c_expr}, Call::PureIntrinsic);
    input_1_ = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {a_expr}, Call::PureIntrinsic);
    input_2_ = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {b_expr}, Call::PureIntrinsic);
  }

  Stmt Mutate_(const Realize *op, const Stmt &s) final {
    for (auto bound : op->bounds) {
      auto extent = bound->extent.as<IntImm>();
      if (!extent) {
        vec_for_matrixs_.push_back(1);
        continue;
      }
      vec_for_matrixs_.push_back(extent->value);
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const Provide *op, const Stmt &s) final {
    if (sync_compute_flag_) {
      auto operator_c = op->func.as<OperationNode>();
      auto operator_c_shape = operator_c->output_shape(0);
      ldc_ = operator_c_shape[operator_c_shape.size() - 1].as<IntImm>()->value;
      // ldc_ = operator_c_shape[0].as<IntImm>()->value;
    }
    if (find_matrix_b_) {
      find_matrix_b_ = false;
      if (auto call = op->value.as<Call>()) {
        auto index = Mul::make(call->args[call->args.size() - 1],
                               make_const(Int(32), matmul_size[INDEX_K]));
        Array<Expr> args = call->args;
        args.Set(args.size() - 2, FloorDiv::make(index, make_const(Int(32), matmul_size[INDEX_N])));
        args.Set(args.size() - 1, FloorMod::make(index, make_const(Int(32), matmul_size[INDEX_N])));
        Expr new_value = Call::make(call->type, call->name, args, call->call_type, call->func, call->value_index);
        matrix_b_ = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {new_value}, Call::PureIntrinsic);
      } else {
        matrix_b_ = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {op->value}, Call::PureIntrinsic);
      }
    }
    if (find_matrix_a_) {
      find_matrix_a_ = false;
      matrix_a_ = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {op->value}, Call::PureIntrinsic);
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const For *op, const Stmt &s) final {
    if (sync_compute_flag_) {
      // mnk_.push_back(op->extent.as<IntImm>()->value);
      return IRMutator::Mutate(op->body);
    }
    return IRMutator::Mutate_(op, s);
  }

  std::vector<int64_t> vec_for_matrixs_;
  std::vector<int64_t> mnk_;

  std::string attrs_key_;
  bool sync_compute_flag_{false};
  int64_t ldc_{0};
};

class GemmCheck : public IRVisitor {
 public:
  bool IsGemm() { return is_gemm_; }

 private:
  void Visit_(const AttrStmt *op) final {
    if (op->attr_key == PACKA) {
      is_gemm_ = true;
    }
    IRVisitor::Visit_(op);
  }

 private:
  bool is_gemm_{false};
};
class GetOutputInput : public IRMutator {
  public:
   Stmt Mutate_(const Provide *op, const Stmt &s) final {
      input_ = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {op->value}, Call::PureIntrinsic);

      Array<Expr> args;
      for (size_t i = 0; i < matmul_size.size() - 1; ++i) {
        args.push_back(make_const(Int(32), 0));
      }
      Expr output = Call::make(op->value.type(), op->func->func_name(), args, Call::Halide, op->func);
      output_ = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {output}, Call::PureIntrinsic);
      return IRMutator::Mutate_(op, s);
    }

  Expr output_;
  Expr input_;
};

class ReconstructLayoutOfDNNL : public IRMutator {
 public:
  ReconstructLayoutOfDNNL(Expr a, Expr b, int64_t m, int64_t n, int64_t k, Expr mb) :
                          a_local_(a), b_local_(b), m_(m), n_(n), k_(k){
                            matrix_b_ = mb;
                          }
  Expr matrix_b_;
  Expr matrix_b_packed_;
  bool matrix_b_is_row_{true};
  bool need_pack_{true};

  class Changeoffset : public IRMutator {

    Expr Mutate_(const Call *op, const Expr &e) {
      if (op->name.find("local") != std::string::npos) {
        Array<Expr> args = {make_const(Int(32), 0), make_const(Int(32), 0)};
        return Call::make(op->type, op->name, args, op->call_type, op->func, op->value_index);
      }
      return IRMutator::Mutate_(op, e);
    }
  };

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    auto attr_key = op->attr_key;
    is_matrix_a_ = attr_key.find(MATRIX_A) != std::string::npos;
    is_matrix_b_ = attr_key.find(MATRIX_B) != std::string::npos;
    is_col_major_ = attr_key.find(COL_MAJOR) != std::string::npos;
    is_row_major_ = attr_key.find(ROW_MAJOR) != std::string::npos;
    if (attr_key == PREPARE_PACK) {
      need_pack_ = false;
    }
    auto body = IRMutator::Mutate_(op, s);
    Changeoffset test;
    GetOutputInput g;
    g.Mutate(op->body);
    if (is_matrix_a_) {
      is_matrix_a_ = false;
      auto new_local = test.Mutate(a_local_adr);
      Expr e;
      if (is_row_major_) {
        e = Call::make(Handle(), RowMajorPackA, {extent1_, extent0_, g.input_, load_offset_, g.output_}, Call::Intrinsic);
      } else {
        e = Call::make(Handle(), ColMajorPackA, {extent0_, extent1_, g.input_, load_offset_, g.output_}, Call::Intrinsic);
      }
      return Evaluate::make(e);
    }
    if (is_matrix_b_) {
      auto new_local = test.Mutate(b_local_adr);
                        is_matrix_b_ = false;
      Expr e;
      matrix_b_packed_ = g.output_;

      if (is_row_major_) {
        e = Call::make(Handle(), RowMajorPackB, {extent0_, extent1_, g.input_, load_offset_, g.output_}, Call::Intrinsic);
      } else {
        matrix_b_is_row_ = false;
        e = Call::make(Handle(), ColMajorPackB, {extent1_, extent0_, g.input_, load_offset_, g.output_}, Call::Intrinsic);
      }
      if (need_pack_) {
        return Evaluate::make(e);
      } else {
        return Evaluate::make(IntImm::make(Int(32), 0));
      }
    }
    return body;
  }

  Stmt Mutate_(const Realize *op, const Stmt &s) final {
    auto block_ptr = op->body.as<Block>();
    if (!block_ptr) {
      return IRMutator::Mutate_(op, s);
    }
    auto attr_ptr = block_ptr->first.as<AttrStmt>();
    if (!attr_ptr) {
      return IRMutator::Mutate_(op, s);
    }
    auto local_name = op->func->func_name();
    if (local_name.find("input") == std::string::npos) {
      return IRMutator::Mutate_(op, s);
    }
    extent0_ = op->bounds[op->bounds.size() - 2]->extent;
    extent1_ = op->bounds[op->bounds.size() - 1]->extent;
    return IRMutator::Mutate_(op, s);
  }
  Expr extent0_;
  Expr extent1_;

  Stmt Mutate_(const Provide *op, const Stmt &s) final {
    if (is_matrix_a_) {
      // a_local_adr = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {a_local_}, Call::PureIntrinsic);
      a_local_adr = a_local_;
      load_offset_ = (is_row_major_ ? matmul_size[INDEX_K]:matmul_size[INDEX_M]);
      a_adr = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {op->value}, Call::PureIntrinsic);
    }
    if (is_matrix_b_) {
      b_local_adr = b_local_;
      load_offset_ = (is_row_major_ ? matmul_size[INDEX_N]:matmul_size[INDEX_K]);
      b_adr = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {op->value}, Call::PureIntrinsic);
    }
    return IRMutator::Mutate_(op, s);
  }

  Expr Mutate_(const Variable *op, const Expr &s) final {
    if (is_matrix_a_ || is_matrix_b_) {
      Var var = Downcast<Var>(s);
      if (for_iteration_.find(var) != for_iteration_.end()) {
        return for_iteration_[var];
      }
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const For *op, const Stmt &s) final {
    for_iteration_[op->loop_var] = op->extent;
    return IRMutator::Mutate_(op, s);
  }

  Expr GetLoadOffset(const Provide *op) {
    auto input = op->value.as<Call>();
    auto ret = Substitute(input->args[1], for_iteration_);
    auto ret1 = Simplify(ret);
    return ret1;
  }
  bool is_matrix_a_ = false;
  bool is_matrix_b_ = false;
  bool is_col_major_ = false;
  bool is_row_major_ = false;
  Expr a_local_;
  Expr b_local_;
  Expr a_local_adr;
  Expr b_local_adr;
  Expr a_adr;
  Expr b_adr;
  Expr load_offset_;
  int64_t m_;
  int64_t n_;
  int64_t k_;
  std::unordered_map<Var, Expr, NodeHash, NodeEqual> for_iteration_;
};

class ModifyTheLocalOffsetTest : public IRMutator {
 public:
  ModifyTheLocalOffsetTest() = default;

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if (op->attr_key.find("matrix") != std::string::npos ||
        op->attr_key.find("tensor_c") != std::string::npos) {
      is_matrix = true;
      vars_.resize(0);
    }
    auto stmt = IRMutator::Mutate_(op, s);
    is_matrix = false;
    return stmt;
  }

  Stmt Mutate_(const For *op, const Stmt &s) {
    if (is_matrix) {
      vars_.push_back(op->loop_var);
    }
    return IRMutator::Mutate_(op, s);
  }

  Expr Mutate_(const Variable *op, const Expr &s) {
    for (auto &i : vars_) {
      if (i.get() == op) {
        return make_const(Int(32), 0);
      }
    }
    return s;
  }

 private:
  bool is_matrix = false;
  Expr input;
  std::vector<Var> vars_;
};

class GetTensorAddress : public IRMutator {
 public:
  GetTensorAddress(Expr &s) {
    addr = this->Mutate(s);
  }

  Expr Mutate_(const IntImm *op, const Expr &s) {
    return make_const(Int(32), 0);
  }
  Expr addr;
};

class DeleteKernel: public IRMutator {
 public:
  DeleteKernel() {}
  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if (op->attr_key.find("insert_sync") != std::string::npos) {
      if (auto b = op->body.as<Block>()) {
        return b->rest;
      }
    }
    return IRMutator::Mutate_(op, s);
  }
};


class PackedReconstruction : public IRMutator {
 public:
  explicit PackedReconstruction() {}

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) final {
    if (op->attr_key == GEMM_PACK_A) {
      int value = op->value.as<IntImm>()->value;
      a_block_size_ = value;
    } else if (op->attr_key == GEMM_PACK_B) {
      int value = op->value.as<IntImm>()->value;
      b_block_size_ = value;
    } else {
      auto value_ptr = op->value.as<StringImm>();
      if (!value_ptr) {
        return IRMutator::Mutate_(op, s);
      }
      auto value = value_ptr->value;
      if (value == "col_major_matrix_b") {
        bool trans = transpose_;
        transpose_ = true;
        auto name = RowMajorPackB;
        auto body = IRMutator::Mutate(op->body);
        auto new_provide = air::ir::Substitute(trans_provide_, replace_var_);
        replace_var_.clear();
                                auto provide = new_provide.as<Provide>();
        auto src_func = provide->value.as<Call>()->func;
        const Operation *dst_op = static_cast<const Operation*>(&(provide->func));
        const Operation *src_op = static_cast<const Operation*>(&(src_func));
        auto k = dst_op->output(0)->shape[0];
        auto n = dst_op->output(0)->shape[1];
        auto stride = src_op->output(0)->shape[1];
        Expr output = Call::make(provide->value.type(), provide->func->func_name(),
                                 provide->args, Call::Halide, provide->func);
        auto input_addr = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {provide->value},
                                     Call::PureIntrinsic);
        auto output_addr = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {output}, Call::PureIntrinsic);
        auto call = Call::make(Handle(), name, {k, n, input_addr, stride, output_addr}, Call::Extern);
        transpose_ = trans;
        return Evaluate::make(call);
      } else if(value == "row_major_matrix_b") {
      } else if(value == "col_major_matrix_a") {
      } else if(value == "row_major_matrix_a") {
        bool trans = transpose_;
        transpose_ = true;
        auto name = RowMajorPackA;
        auto body = IRMutator::Mutate(op->body);
        auto new_provide = air::ir::Substitute(trans_provide_, replace_var_);
        replace_var_.clear();
                                auto provide = new_provide.as<Provide>();
        auto src_func = provide->value.as<Call>()->func;
        const Operation *dst_op = static_cast<const Operation*>(&(provide->func));
        const Operation *src_op = static_cast<const Operation*>(&(src_func));
        auto k = dst_op->output(0)->shape[0];
        auto n = dst_op->output(0)->shape[1];
        auto stride = src_op->output(0)->shape[1];
        Expr output = Call::make(provide->value.type(), provide->func->func_name(),
                                 provide->args, Call::Halide, provide->func);
        auto input_addr = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {provide->value},
                                     Call::PureIntrinsic);
        auto output_addr = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {output}, Call::PureIntrinsic);
        auto call = Call::make(Handle(), name, {k, n, input_addr, stride, output_addr}, Call::Extern);
        transpose_ = trans;
        return Evaluate::make(call);
        // return body;
      }
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const For *op, const Stmt &s) final {
    if (transpose_) {
                        replace_var_.emplace(op->loop_var.get(), make_const(Int(32), 0));
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const Realize *op, const Stmt &s) final {
    return IRMutator::Mutate_(op, s);
                auto block_ptr = op->body.as<Block>();
    if (!block_ptr) {
      return IRMutator::Mutate_(op, s);
    }
    auto attr_ptr = block_ptr->first.as<AttrStmt>();
    if (!attr_ptr) {
      return IRMutator::Mutate_(op, s);
    }
    auto attr_key = attr_ptr->attr_key;
    auto matrix_name = attr_key.size() >= 8 ? attr_key.substr(attr_key.size() - 8) : "";
    auto local_name = op->func->func_name();
    Region new_bounds;
    if (matrix_name == "matrix_a") {
      a_func_ = op->func;
      new_bounds.push_back(Range::make_by_min_extent(op->bounds[1]->min,
                                                     floordiv(op->bounds[1]->extent, a_block_size_)));
      new_bounds.push_back(Range::make_by_min_extent(op->bounds[0]->min, op->bounds[0]->extent));
      new_bounds.push_back(Range::make_by_min_extent(op->bounds[1]->min, a_block_size_));
    } else if (matrix_name == "matrix_b") {
      b_func_ = op->func;
      new_bounds.push_back(Range::make_by_min_extent(op->bounds[1]->min,
                                                     floordiv(op->bounds[1]->extent, b_block_size_)));
      new_bounds.push_back(Range::make_by_min_extent(op->bounds[0]->min, op->bounds[0]->extent));
      new_bounds.push_back(Range::make_by_min_extent(op->bounds[1]->min, b_block_size_));
    } else {
      new_bounds = op->bounds;
    }
    auto body = IRMutator::Mutate(op->body);
    return Realize::make(op->func, op->value_index, op->type, new_bounds, op->condition, body);
  }

  Stmt Mutate_(const Provide *op, const Stmt &s) final {
    if (op->func == a_func_ || op->func == b_func_) {
      auto block_size = op->func == a_func_ ? a_block_size_ : b_block_size_;
      auto provide = Provide::make(op->func, op->value_index, op->value,
          {floordiv(op->args[1], block_size), op->args[0], indexmod(op->args[1], block_size)});
      if (transpose_) {
        trans_provide_ = provide;
      }
      return provide;
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const IfThenElse *op, const Stmt &s) final {
    return s;
    // return IfThenElse::make(0, op->then_case);
  }

  Expr Mutate_(const Call *op, const Expr &e) final {
    if (op->func == a_func_) {
      return Call::make(op->type, op->name,
                        {floordiv(op->args[1], a_block_size_), op->args[0], indexmod(op->args[1], a_block_size_)},
                        op->call_type, op->func, op->value_index);
    } else if (op->func == b_func_) {
      return Call::make(op->type, op->name,
                        {floordiv(op->args[1], b_block_size_), op->args[0], indexmod(op->args[1], b_block_size_)},
                        op->call_type, op->func, op->value_index);
    }
    return IRMutator::Mutate_(op, e);
  }

 private:

  FunctionRef a_func_;
  FunctionRef b_func_;
  int a_block_size_ = 8;
  int b_block_size_ = 4;
  Stmt trans_provide_;
  bool transpose_{false};
  std::unordered_map<const Variable *, Expr> replace_var_;
};

class MakeParallel: public IRMutator {
 public:
  Stmt Mutate_(const For *op, const Stmt &s) {
    if (flag_ == 0) {
      flag_ = 1;
      return For::make(op->loop_var, op->min, op->extent, ForType::Parallel, op->device_api, op->body);
    }
    return IRMutator::Mutate_(op, s);
  }
  int flag_{0};
};

class PackB: public IRMutator {
 public:
  class ChangInput: public IRMutator {
   public:
    ChangInput(Operation op): op_(op) {}
    ~ChangInput() = default;


    Expr Mutate_(const Call *op, const Expr &e) final {
      if (op->name == RowMajorPackB || op->name == ColMajorPackB) {
        return e;
      }
      if (op->name != matmul_inputs[2]) {
        return IRMutator::Mutate_(op, e);
      }
      auto res = Call::make(op->type, op_->func_name(), op->args, op->call_type, op_);
      return res;
    }

    Operation op_;
  };

  class FlatternPackB: public IRMutator {
   public:
    Expr Mutate_(const Call *op, const Expr &e) final {
      if (op->name != PACKB_TENSOR) {
        return IRMutator::Mutate_(op, e);
      }
      auto index = Mul::make(op->args[1], make_const(op->args[1].type(), matmul_size[INDEX_K]));
      auto res = Call::make(op->type, op->name, {index}, op->call_type, op->func);
      return res;
    }
  };

  Stmt Mutate_(const Block *op, const Stmt &s) {
    auto e = op->first.as<Evaluate>();
    if (e && e->value.as<IntImm>()) {
      return op->rest;
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) {
    if (op->attr_key == air::ir::attr::realize_scope) {
      auto op_node = op->node.as<OperationNode>();
      if (op_node) {
        if (op_node->name == PACKB_TENSOR && op->body.as<Realize>()) {
          return op->body.as<Realize>()->body;
        }
      }
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Run(Stmt &s, Expr matrix_b, Expr matrix_b_packed, bool is_row) {
    Expr call;
    Array<Expr> shape;
    auto input = GetTensorAddress(matrix_b).addr;
    if (is_row) {
      shape = {Expr(matmul_size[INDEX_K]), Expr(matmul_size[INDEX_N])};
    } else {
      shape = {Expr(matmul_size[INDEX_N]), Expr(matmul_size[INDEX_K])};
    }

    auto dtype = Float(32);
    if (auto c = matrix_b.as<Call>()) {
      if (auto b = c->args[0].as<Call>()) {
        dtype = b->type;
      }
    }
    auto tensor = placeholder(shape, dtype, PACKB_TENSOR);

    Array<Expr> args = {make_const(Int(32), 0), make_const(Int(32), 0)};
    Expr output = Call::make(dtype, PACKB_TENSOR, args, Call::Halide, Downcast<FunctionRef>(tensor->op));
    output = Call::make(Handle(), air::ir::intrinsic::tvm_address_of, {output}, Call::PureIntrinsic);

    if (is_row) {
      call = Call::make(Handle(), RowMajorPackB, {Expr(matmul_size[INDEX_K]),
        Expr(matmul_size[INDEX_N]), input, matmul_size[INDEX_N], output}, Call::Intrinsic);
    } else {
      call = Call::make(Handle(), ColMajorPackB, {Expr(matmul_size[INDEX_K]),
        Expr(matmul_size[INDEX_N]), input, matmul_size[INDEX_N], output}, Call::Intrinsic);
    }
    auto pack_b = Evaluate::make(call);
    auto new_stmt = this->Mutate(s);
    new_stmt = Block::make({pack_b, new_stmt});

    Region bounds;
    bounds.push_back(Range::make_by_min_extent(make_const(Int(32), 0), Mul::make(shape[0], shape[1])));
    new_stmt = Realize::make(Downcast<FunctionRef>(tensor->op), 0, dtype, bounds, make_const(Bool(1), true), new_stmt);
    new_stmt = AttrStmt::make(tensor->op, air::ir::attr::realize_scope, Expr("local"), new_stmt);

    ChangInput ch(tensor->op);
    new_stmt = ch.Mutate(new_stmt);

    new_stmt = FlatternPackB().Mutate(new_stmt);
    return new_stmt;
  }

};

class NoPackB: public IRMutator {
 public:
  class GetInput: public IRVisitor {
   public:
    FunctionRef get(Stmt s) {
      this->Visit(s);
      if (!input_op_.defined()) {
        LOG(INFO) << "Not find input tensor !";
        return FunctionRef();
      }
      return input_op_;
    }
    void Visit_(const Call *op) {
      if (op->name == RowMajorPackB || op->name == ColMajorPackB) {
        auto input = op->args[2];
        auto call = input.as<Call>();
        if (call && call->args[0].as<Call>()) {
          input_op_ = call->args[0].as<Call>()->func;
          return IRVisitor::Visit_(op);
        }
      }
      return IRVisitor::Visit_(op);
    }
    FunctionRef input_op_;
  };

  Stmt Run(Stmt s) {
    op_ = GetInput().get(s);
    return this->Mutate(s);
  }

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) {
    if (auto res = op->node.as<PlaceholderOpNode>()) {
      if (res->name == PACKB_TENSOR) {
        auto body = op->body;
        body = body.as<Realize>()->body;
        body = body.as<Block>()->rest;
        return Mutate(body);
      }
    }
    return IRMutator::Mutate_(op, s);
  }

  Expr Mutate_(const Call *op, const Expr &s) final {
    if (op->name == PACKB_TENSOR) {
      auto args = op->args;
      Array<Expr> new_args = {FloorDiv::make(Mul::make(op->args[0], make_const(Int(32), matmul_size[INDEX_K])), make_const(Int(32), matmul_size[INDEX_N])),
                              FloorMod::make(Mul::make(op->args[0], make_const(Int(32), matmul_size[INDEX_K])), make_const(Int(32), matmul_size[INDEX_N]))};
      return Call::make(op->type, op_->func_name(), new_args, op->call_type, op_);
    }
    return IRMutator::Mutate_(op, s);
  }

  FunctionRef op_;
};

Stmt GemmFactor(const Stmt &stmt) {
  GemmCheck checker;
  checker.Visit(stmt);
  if (!checker.IsGemm()) {
    return stmt;
  }
  // ModifyTheLocalOffset modify;
  // Stmt s = modify.Mutate(stmt);

  ModifyTheLocalOffsetTest modify1;
  s = modify1.Mutate(s);

  GemmCompute gemm_compute;
  s = gemm_compute.Mutate(s);
  ReconstructLayoutOfDNNL dnnl(gemm_compute.input_1_, gemm_compute.input_2_,
                             gemm_compute.mnk_size_[GemmMNK::M], gemm_compute.mnk_size_[GemmMNK::N],
                             gemm_compute.mnk_size_[GemmMNK::K], gemm_compute.matrix_b_);
  s = dnnl.Mutate(s);
  //PackedReconstruction packed_reconstruction;
  //s = packed_reconstruction.Mutate(s);
  //ModifyTheLocalOffsetTest test;
  //s = test.Mutate(s);
  DeleteKernel d;
  s = d.Mutate(s);
  if (!dnnl.need_pack_) {
    // for test precise in akg
    // s = PackB().Run(s, dnnl.matrix_b_, dnnl.matrix_b_packed_, dnnl.matrix_b_is_row_);
    // for running in network
    s = NoPackB().Run(s);
  }
  // MakeParallel m;
  // s = m.Mutate(s);
  return s;
}

}  // namespace ir
}  // namespace akg
