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

#include "composite/optimize/conv_optimize.h"

namespace akg {
namespace {
class OpCollector : public IRVisitor {
 public:
  explicit OpCollector() = default;
  ~OpCollector() override = default;

  int GetOpCounts(const Stmt &stmt) {
    IRVisitor::Visit(stmt);
    return op_counts_;
  }

  void Visit_(const Provide *op) final {
    op_counts_++;
    IRVisitor::Visit_(op);
  }

 private:
  int op_counts_{0};
};
}  // namespace

/* Convert Conv2D to BatchMatMul in some conditions.
 *
 *  output_0_0(32, 26, 26, 256) = Conv2D(input_0(32, 26, 26, 512), input_1(256, 1, 1, 512))
 *  ------------>
 *  input_0_reshape(21632, 512) = Reshape(input_0(32, 26, 26, 512))
 *  input_1_reshape(256, 512) = Reshape(input_1(256, 1, 1, 512))
 *  output_0_0_reshape(21632, 256) = BatchMatMul(input_0_reshape(21632, 512), input_1_reshape(256, 512))
 *  output_0_0(32, 26, 26, 256) = Reshape(output_0_0_reshape(21632, 256))
 *
 *  If there is only one operator in the json file, the last Reshape stmt above will be omitted.
 */
class ConvOptimizer : public IRMutator {
 public:
  explicit ConvOptimizer() = default;
  ~ConvOptimizer() override = default;

  Stmt Optimize(const Stmt &stmt) {
    OpCollector op_collector;
    op_counts_ = op_collector.GetOpCounts(stmt);
    return IRMutator::Mutate(stmt);
  }

  Stmt Mutate_(const AttrStmt *op, const Stmt &s) {
    if (op->node.as<StrMapNode>() != nullptr) {
      op_attrs_ = Downcast<Map<std::string, NodeRef>>(op->node);
    }
    can_optimize_ = false;
    auto body = this->Mutate(op->body);
    if (can_optimize_) {
      can_optimize_ = false;
      return body;
    }
    return IRMutator::Mutate_(op, s);
  }

  Stmt Mutate_(const Provide *op, const Stmt &s) {
    auto call = op->value.as<Call>();
    if (!op->func.defined() || call == nullptr || call->name != "Conv2D" || op_attrs_.empty() ||
        op_attrs_.find("can_optimize_to_batchmatmul") == op_attrs_.end()) {
      return IRMutator::Mutate_(op, s);
    }
    auto can_optimize = op_attrs_["can_optimize_to_batchmatmul"].as<IntImm>();
    if (can_optimize == nullptr || can_optimize->value == 0) {
      return IRMutator::Mutate_(op, s);
    }
    can_optimize_ = true;

    auto args = call->args;
    CHECK_EQ(args.size(), 2);
    Tensor tensor0 = RecoverTensor(args[0]);
    Tensor tensor1 = RecoverTensor(args[1]);
    CHECK(tensor0.defined() && tensor1.defined());
    auto shape0 = tensor0->shape;
    auto shape1 = tensor1->shape;
    CHECK(shape0.size() == 4 && shape1.size() == 4);

    // tensor0, 4D to 2D: (N, H, W, C) --> (N*H*W, C)
    Array<Expr> reshape0{shape0[0] * shape0[1] * shape0[2], shape0[3]};
    // tensor1, 4D to 2D: (out_channel, h, w, C) --> (out_channel, C), where h = w = 1
    Array<Expr> reshape1{shape1[0], shape1[3]};
    // output, 2D: (N*H*W, out_channel)
    Array<Expr> reshape_out{reshape0[0], reshape1[0]};

    auto reshape_tensor0 = placeholder(reshape0, tensor0->dtype, tensor0->op->name + "_reshape");
    auto reshape_tensor1 = placeholder(reshape1, tensor1->dtype, tensor1->op->name + "_reshape");
    auto reshape_tensor_out = placeholder(reshape_out, tensor0->dtype, op->func->func_name() + "_reshape");

    std::vector<Stmt> stmts;
    stmts.push_back(ConstructReshape(tensor0, reshape_tensor0->op, reshape0));
    stmts.push_back(ConstructReshape(tensor1, reshape_tensor1->op, reshape1));
    if (op_counts_ == 1) {
      stmts.push_back(ConstructBatchMatmul(reshape_tensor0, reshape_tensor1, op->func, reshape_out));
    } else {
      stmts.push_back(ConstructBatchMatmul(reshape_tensor0, reshape_tensor1, reshape_tensor_out->op, reshape_out));
      stmts.push_back(ConstructReshape(reshape_tensor_out, op->func, op->args));
    }
    return Block::make(stmts);
  }

 private:
  Map<std::string, NodeRef> op_attrs_;
  bool can_optimize_{false};
  int op_counts_{0};

  Expr WrapTensor(const Tensor &tensor) {
    CHECK(tensor.defined());
    return Call::make(tensor->dtype, tensor->op->name, tensor->shape, Call::CallType::Halide, tensor->op);
  }

  Stmt ConstructReshape(const Tensor &src, const FunctionRef &dst_func, const Array<Expr> &dst_shape) {
    CHECK(src.defined());
    CHECK(dst_func.defined());
    auto reshape_stmt = Provide::make(
      dst_func, 0, Call::make(src->dtype, "Reshape", {WrapTensor(src)}, Call::CallType::PureIntrinsic), dst_shape);
    Map<std::string, NodeRef> attrs;
    attrs.Set("shape", dst_shape);
    return AttrStmt::make(attrs, "attrs", Expr(1), reshape_stmt);
  }

  Stmt ConstructBatchMatmul(const Tensor &src0, const Tensor &src1, const FunctionRef &dst_func,
                            const Array<Expr> &dst_shape) {
    CHECK(src0.defined());
    CHECK(src1.defined());
    CHECK(dst_func.defined());
    auto matmul_stmt = Provide::make(
      dst_func, 0,
      Call::make(src0->dtype, "BatchMatMul", {WrapTensor(src0), WrapTensor(src1)}, Call::CallType::PureIntrinsic),
      dst_shape);
    Map<std::string, NodeRef> attrs;
    attrs.Set("transpose_a", Expr(false));
    attrs.Set("transpose_b", Expr(true));
    return AttrStmt::make(attrs, "attrs", Expr(1), matmul_stmt);
  }
};

Stmt ConvOpt::Run(const Stmt &s) { return ConvOptimizer().Optimize(s); }
}  // namespace akg
