/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "ccsrc/base/ms_kernels_internal/graphmode/internal_kernel_mod.h"
#include "mindspore/ccsrc/ms_extension/api.h"
#include "ccsrc/utils/utils.h"

namespace ms_custom_ops {
enum class InputIndex : size_t {
  kInputTokenIndex = 0,
  kInputIdxArrIndex = 1,
  kInputGroupNumIndex = 2,
  kInputKIndex = 3,
  kInputKInnerIndex = 4,
};

enum class OutputIndex : size_t { kOutputIndex = 0 };

// =============================================================================
// GRAPH MODE IMPLEMENTATION
// =============================================================================

class OPS_API CustomGroupTopkOpFuncImpl : public OpFuncImpl {
 public:
  ShapeArray InferShape(const PrimitivePtr &primitive,
                        const InferInfoPtrList &input_infos) const override {
    return {input_infos[static_cast<size_t>(InputIndex::kInputTokenIndex)]->GetShape()};
  }

  std::vector<TypeId> InferType(const PrimitivePtr &primitive,
                                const InferInfoPtrList &input_infos) const override {
    return {input_infos[static_cast<size_t>(InputIndex::kInputTokenIndex)]->GetType()};
  }

  bool GeneralInferRegistered() const override { return true; }
};

class CustomGroupTopk : public InternalKernelMod {
 public:
  CustomGroupTopk() : InternalKernelMod() {}
  ~CustomGroupTopk() = default;

  void InitKernelInputsOutputsIndex() override {
    kernel_inputs_index_ = {
      static_cast<size_t>(InputIndex::kInputTokenIndex), static_cast<size_t>(InputIndex::kInputIdxArrIndex)};
    kernel_outputs_index_ = {static_cast<size_t>(OutputIndex::kOutputIndex)};
  }

 protected:
  internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                       const internal::OutputsImmutableInfoList &outputs,
                                       const std::vector<KernelTensor *> &ms_inputs,
                                       const std::vector<KernelTensor *> &ms_outputs) override {
    internal::GroupTopkParam param;
    auto input_group_num = ms_inputs.at(static_cast<size_t>(InputIndex::kInputGroupNumIndex));
    auto input_k = ms_inputs.at(static_cast<size_t>(InputIndex::kInputKIndex));
    auto input_k_inner = ms_inputs.at(static_cast<size_t>(InputIndex::kInputKInnerIndex));
    if (input_group_num->dtype_id() == TypeId::kNumberTypeInt64 && input_k->dtype_id() == TypeId::kNumberTypeInt64 &&
        input_k_inner->dtype_id() == TypeId::kNumberTypeInt64) {
      param.group_num = static_cast<int32_t>(input_group_num->GetValue<int64_t>().value());
      param.k = static_cast<int32_t>(input_k->GetValue<int64_t>().value());
      param.k_inner = static_cast<int32_t>(input_k_inner->GetValue<int64_t>().value());
    } else {
      MS_LOG(EXCEPTION) << "GroupTopk [group_num, k, k_inner]'s dtype should all be kNumberTypeInt64, but is ["
                        << TypeIdToString(input_group_num->dtype_id()) << ", "
                        << TypeIdToString(input_k->dtype_id()) << ","
                        << TypeIdToString(input_k_inner->dtype_id()) << "]";
    }
    return internal::CreateGroupTopkOp(inputs, outputs, param, internal::kInternalGroupTopkOpName);
  }
};
} // namespace ms_custom_ops

REG_GRAPH_MODE_OP(group_topk, ms_custom_ops::CustomGroupTopkOpFuncImpl,
                  ms_custom_ops::CustomGroupTopk);

// =============================================================================
// PYBOOST MODE IMPLEMENTATION
// =============================================================================

#include "internal_pyboost_runner.h"

namespace ms_custom_ops {
class GroupTopkRunner : public InternalPyboostRunner {
 public:
  using InternalPyboostRunner::InternalPyboostRunner;

  void SetGroupNum(const int32_t &group_num) { this->group_num_ = group_num; }
  void SetK(const int32_t &k) { this->k_ = k; }
  void SetKInner(const int32_t &k_inner) { this->k_inner_ = k_inner; }

 protected:
  internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                       const internal::OutputsImmutableInfoList &outputs) override {
    internal::GroupTopkParam param;
    param.group_num = this->group_num_;
    param.k = this->k_;
    param.k_inner = this->k_inner_;

    return internal::CreateGroupTopkOp(inputs, outputs, param, internal::kInternalGroupTopkOpName);
  }

 private:
  int32_t group_num_{0};
  int32_t k_{0};
  int32_t k_inner_{0};
};

void npu_group_topk(const ms::Tensor &token, const ms::Tensor &idx_arr, int64_t group_num, int64_t k,
                    std::optional<int64_t> k_inner) {
  auto op_name = "GroupTopk";
  auto runner = std::make_shared<ms_custom_ops::GroupTopkRunner>(op_name);
  MS_EXCEPTION_IF_NULL(runner);

  runner->SetGroupNum(static_cast<int32_t>(group_num));
  runner->SetK(static_cast<int32_t>(k));

  if (k_inner.has_value()) {
    runner->SetKInner(static_cast<int32_t>(k_inner.value()));
  }

  // Setup the runner with all parameters (including hash calculation)
  runner->Setup(op_name, token, idx_arr, group_num, k, k_inner);

  std::vector<ms::Tensor> inputs = {token, idx_arr};
  std::vector<ms::Tensor> outputs = {};
  runner->GetOrCreateKernel(inputs, outputs);
  runner->Run(inputs, outputs);
  return;
}
}  // namespace ms_custom_ops

auto pyboost_group_topk(const ms::Tensor &token, const ms::Tensor &idx_arr, int64_t group_num, int64_t k,
                        std::optional<int64_t> k_inner) {
  return ms::pynative::PyboostRunner::Call<0>(ms_custom_ops::npu_group_topk, token, idx_arr, group_num, k, k_inner);
}

MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
  m.def("group_topk", &pyboost_group_topk, "Group Topk", pybind11::arg("token"), pybind11::arg("idx_arr"),
        pybind11::arg("group_num"), pybind11::arg("k"), pybind11::arg("k_inner") = 1);
}
