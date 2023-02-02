/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include <tvm/tensor.h>
#include <tvm/ir_mutator.h>
#include <tvm/ir_visitor.h>
#include <tvm/ir_functor_ext.h>
#include <tvm/api_registry.h>
#include <tvm.h>
#include <limits>
#include <algorithm>
#include "pass/utils.h"
#include "pass/rewrite_simplify_cce.h"

namespace akg {
namespace ir {
static constexpr int INT32 = 32;
class BiasExtractor : public IRVisitor {
 public:
  BiasExtractor() {}
  ~BiasExtractor() override = default;

  void Extract(const Expr &e) {
    this->Visit(e);
    LOG(INFO) << "[BiasExtractor] extract " << e << " result:\n  mad_bias = " << mad_bias_;
  }

  void Visit_(const Add *op) {
    add_cnt_ += 1;
    this->Visit(op->a);
    if (is_c_) {
      mad_bias_ = op->b;
    } else {
      this->Visit(op->b);
      if (is_c_) {
        mad_bias_ = op->a;
      }
    }
    IRVisitor::Visit_(op);
  }

  void Visit_(const Call *op) {
    is_c_ = (op->name == matrix_c_name_);
    IRVisitor::Visit_(op);
  }

  void SetMatrixCName(const std::string &matrix_c_name) { matrix_c_name_ = matrix_c_name; }

  Expr GetMadBias() { return mad_bias_; }

  bool CanInitC() {
    // Add `Can Init C` logic here.
    // Currently, we only enable c init when we have only one add in post fusion statement.
    if (!mad_bias_.defined()) {
      return false;
    }
    if (add_cnt_ > 1) {
      return false;
    }
    return true;
  }

 private:
  std::string matrix_c_name_;
  bool is_c_{false};
  int add_cnt_{0};
  Expr mad_bias_;
};

class InitMatrixcWithBiasMutator : public IRMutator {
 public:
  explicit InitMatrixcWithBiasMutator(bool mark_skip_to_three_address) {
    mark_skip_to_three_address_ = mark_skip_to_three_address;
    extractor_ = std::make_unique<BiasExtractor>();
  }
  ~InitMatrixcWithBiasMutator() override = default;

  Stmt Run(const Stmt &s) {
    (void)this->Mutate(s);
    is_search_ = false;
    LOG(INFO) << "After search, mad bias = " << mad_bias_;
    return (extractor_->CanInitC()) ? this->Mutate(s) : s;
  }

  Stmt Mutate_(const Provide *op, const Stmt &s) {
    bool find_mad_call = false;
    bool is_post_fusion = false;
    // 1. Search matrix c name in mad first;
    // 2. Search matrix c post fusion statement after that.
    air::ir::PostOrderVisit(op->value, [&find_mad_call, &is_post_fusion, this](const NodeRef &node) {
      if (const auto call = node.as<Call>()) {
        // Matrix_C = mad(Matrix_C, (Matrix_A * Matrix_B))
        if (call->name == mad_call_ && call->args.size() == 2 && call->args[0].as<Call>()) {
          find_mad_call = true;
          matrix_c_name_ = call->args[0].as<Call>()->name;
        } else if (call->name == matrix_c_name_) {
          // First PostFusion Stmt of Matrix_C
          post_mxc_ = Downcast<Expr>(node);
          is_post_fusion = true;
        }
      }
    });

    if (is_search_ && is_post_fusion && !find_mad_call) {
      // Extract mad bias here
      CHECK(extractor_);
      extractor_->SetMatrixCName(matrix_c_name_);
      extractor_->Extract(op->value);
      mad_bias_ = extractor_->GetMadBias();
    }

    if (!is_search_ && !find_mad_call && op->func->func_name() == matrix_c_name_ && mad_bias_.defined()) {
      // Mutate matrix c init stmt:
      // Matrix_C = Old_Value ---> Matrix_C = Old_Value + Bias
      auto init_value = op->value.type() == mad_bias_.type() ? mad_bias_ : Cast::make(op->value.type(), mad_bias_);
      auto matrix_c_init = Provide::make(op->func, op->value_index, Add::make(op->value, init_value), op->args);
      if (mark_skip_to_three_address_) {
        std::string skip_attr_key = "skip_to_three_address";
        matrix_c_init = AttrStmt::make(make_zero(Int(INT32)), skip_attr_key, Expr(1), matrix_c_init);
      }
      std::string init_bias_attr_key = "akg_c_init_bias";
      return AttrStmt::make(make_zero(Int(INT32)), init_bias_attr_key, Expr(1), matrix_c_init);
    } else if (!is_search_ && is_post_fusion && !find_mad_call && mad_bias_.defined() && post_mxc_.defined()) {
      if (post_mxc_.type() != op->value.type()) {
        post_mxc_ = Cast::make(op->value.type(), post_mxc_);
      }
      LOG(INFO) << "Change post fusion value from " << op->value << " to " << post_mxc_;
      return Provide::make(op->func, op->value_index, post_mxc_, op->args);
    }
    auto stmt = IRMutator::Mutate_(op, s);
    return stmt;
  }

 private:
  bool mark_skip_to_three_address_{true};
  std::string mad_call_{"mad"};
  std::string matrix_c_name_;
  Expr mad_bias_{Expr()};
  bool is_search_{true};
  Expr post_mxc_;
  std::unique_ptr<BiasExtractor> extractor_;
};

/**
 * This pass will move bias to the initial value of matrix c so that we can
 * use advanced instruction and leave more space to store maxtric c result.
 *
 * Example Transformation:
 *   MatrixC(...) = 0f
 *   MatrixC(...) = Mad(MatrixC(...), (MatrixA(...) * MatrixB(...)))
 *   MatrixC(...) = MatrixC(...) + Bias(...)
 * ===>
 *   MatrixC(...) = 0f + Bias(...)
 *   MatrixC(...) = Mad(MatrixC(...), (MatrixA(...) * MatrixB(...)))
 *   MatrixC(...) = MatrixC(...)
 */
Stmt InitMatrixcWithBias(Stmt stmt, bool mark_skip_to_three_address) {
  stmt = InitMatrixcWithBiasMutator(mark_skip_to_three_address).Run(stmt);
  return Simplify_cce(stmt);
}
}  // namespace ir
}  // namespace akg
