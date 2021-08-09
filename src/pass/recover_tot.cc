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

namespace akg {
namespace ir {
namespace {
class TotMutator : public IRMutator {
 public:
  TotMutator(const Map<std::string, NodeRef> &tot_info, const Tensor &new_t) : tot_info_(tot_info), new_t_(new_t) {}
  ~TotMutator() override = default;

  /*
  when axis is 0, do below:
  ------------------
  input_0(threadidx.x, threadidx.y)
  ------------------>
  input_0(input_1(threadidx.x), threadidx.y)
  ------------------
  */
  Expr Mutate_(const Call *op, const Expr &e) final {
    if (op->name == tot_info_.at("gather_input0").as<StringImm>()->value) {
      Array<Expr> new_args;
      for (size_t i = 0; i < op->args.size(); ++i) {
        if (i == tot_info_.at("gather_axis").as<UIntImm>()->value) {
          new_args.push_back(
            Call::make(new_t_->dtype, new_t_->op->name, Array<Expr>{op->args[i]}, Call::CallType::Halide, new_t_->op));
          continue;
        }
        new_args.push_back(op->args[i]);
      }
      return Call::make(op->type, op->name, new_args, op->call_type, op->func);
    }
    return IRMutator::Mutate_(op, e);
  }

 private:
  const Map<std::string, NodeRef> &tot_info_;
  const Tensor &new_t_;
};
}  // namespace

Stmt RecoverTOT(const Stmt &stmt, const Map<std::string, NodeRef> &tot_info, const Tensor &new_t) {
  TotMutator tot_mutator(tot_info, new_t);
  return tot_mutator.Mutate(stmt);
}
}  // namespace ir
}  // namespace akg
