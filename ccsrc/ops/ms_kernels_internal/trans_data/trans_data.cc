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

#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include "ccsrc/utils/utils.h"
#include "ccsrc/base/ms_kernels_internal/graphmode/internal_kernel_mod.h"

// =============================================================================
// COMMON FUNCTION
// =============================================================================

namespace ms_custom_ops {

enum class InputIndex : size_t {
  kInputIndex = 0,
  kTransDataFormatIndex = 1,
  kOutCropsIndex = 2,  // Optional outCrops parameter for FRACTAL_NZ_TO_ND
};

enum class OutputIndex : size_t { kOutputIndex = 0 };

inline internal::InternalOpPtr CreateTransDataOpWithParam(const internal::InputsImmutableInfoList &inputs,
                                                          const internal::OutputsImmutableInfoList &outputs,
                                                          int32_t transdata_type,
                                                          const std::vector<int64_t> &out_crops = {}) {
  internal::TransDataParam param;

  // Map transdata_type to internal enum and set appropriate input format
  auto inputs_clone = inputs;
  auto outputs_clone = outputs;

  if (transdata_type == static_cast<int32_t>(TransDataFormat::FRACTAL_NZ_TO_ND)) {
    param.transdataType = internal::TransDataParam::FRACTAL_NZ_TO_ND;
    // For FRACTAL_NZ_TO_ND: input should be FRACTAL_NZ format
    inputs_clone[0].SetFormat(internal::kFormatFRACTAL_NZ);
    outputs_clone[0].SetFormat(internal::kFormatND);
  } else if (transdata_type == static_cast<int32_t>(TransDataFormat::ND_TO_FRACTAL_NZ)) {
    param.transdataType = internal::TransDataParam::ND_TO_FRACTAL_NZ;
    // For ND_TO_FRACTAL_NZ: input should be ND format
    inputs_clone[0].SetFormat(internal::kFormatND);
    outputs_clone[0].SetFormat(internal::kFormatFRACTAL_NZ);
  } else {
    MS_LOG(EXCEPTION) << "TransData: Invalid transdata_type " << transdata_type
                      << ", valid values are: 0 (FRACTAL_NZ_TO_ND), 1 (ND_TO_FRACTAL_NZ)";
  }

  // Note: outCrops will be auto-calculated by ms_kernels_internal layer
  // We only need to ensure correct output tensor allocation
  param.specialTransdata = internal::TransDataParam::NORMAL;

  return internal::CreateTransDataOp(inputs_clone, outputs_clone, param, internal::kInternalTransDataOpName);
}

// =============================================================================
// GRAPH MODE IMPLEMENTATION
// =============================================================================

class OPS_API CustomTransDataOpFuncImpl : public OpFuncImpl {
 public:
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override {
    // For TransData, output shape depends on the conversion type
    // For now, return the same shape as input (this might need refinement based on actual format conversion)
    return {input_infos[static_cast<size_t>(InputIndex::kInputIndex)]->GetShape()};
  }
  std::vector<TypeId> InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override {
    return {input_infos[static_cast<size_t>(InputIndex::kInputIndex)]->GetType()};
  }
  bool GeneralInferRegistered() const override { return true; }
};

class CustomTransData : public InternalKernelMod {
 public:
  CustomTransData() : InternalKernelMod(), skip_execution_(false) {}
  ~CustomTransData() = default;

  bool Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override {
    bool result = InternalKernelMod::Init(inputs, outputs);
    
    // Check transdata_type to determine if output should be NZ format
    if (inputs.size() > static_cast<size_t>(InputIndex::kTransDataFormatIndex)) {
      auto transdata_type = inputs.at(static_cast<size_t>(InputIndex::kTransDataFormatIndex));
      if (transdata_type->dtype_id() == TypeId::kNumberTypeInt64) {
        int32_t transdata_type_val = static_cast<int32_t>(transdata_type->GetValue<int64_t>().value());
        if (transdata_type_val == static_cast<int32_t>(TransDataFormat::ND_TO_FRACTAL_NZ)) {
          // For ND_TO_FRACTAL_NZ, output will be NZ format
          nz_output_indices_.clear();
          nz_output_indices_.emplace_back(static_cast<size_t>(OutputIndex::kOutputIndex));
        }
      }
    }
    
    return result;
  }

  void InitKernelInputsOutputsIndex() override {
    kernel_inputs_index_ = {static_cast<size_t>(InputIndex::kInputIndex)};
    kernel_outputs_index_ = {static_cast<size_t>(OutputIndex::kOutputIndex)};
  }

  int Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override {
    // Check if any input has shape containing 0
    for (const auto &input : inputs) {
      if (input == nullptr) continue;
      auto shape = input->GetShapeVector();
      for (const auto &dim : shape) {
        if (dim == 0) {
          MS_LOG(INFO) << "TransData: Skipping execution due to zero dimension in input shape: " << shape;
          skip_execution_ = true;
          return KernelMod::Resize(inputs, outputs);  // Skip execution
        }
      }
    }

    skip_execution_ = false;
    // Call base class implementation
    return InternalKernelMod::Resize(inputs, outputs);
  }

  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override {
    // Skip execution if flag is set
    if (skip_execution_) {
      return true;  // Skip execution, return success
    }

    // Call base class implementation
    return InternalKernelMod::Launch(inputs, workspace, outputs, stream_ptr);
  }

 protected:
  internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                       const internal::OutputsImmutableInfoList &outputs,
                                       const std::vector<KernelTensor *> &ms_inputs,
                                       const std::vector<KernelTensor *> &ms_outputs) override {
    auto transdata_type = ms_inputs.at(static_cast<size_t>(InputIndex::kTransDataFormatIndex));
    int32_t transdata_type_val = 0;
    if (transdata_type->dtype_id() == TypeId::kNumberTypeInt64) {
      transdata_type_val = static_cast<int32_t>(transdata_type->GetValue<int64_t>().value());
    } else {
      MS_LOG(EXCEPTION) << "TransData [transdata_type]'s dtype wrong, expect int64, but got: "
                        << transdata_type->dtype_id();
    }

    // Extract outCrops parameter if provided (for FRACTAL_NZ_TO_ND)
    std::vector<int64_t> out_crops;
    if (ms_inputs.size() > static_cast<size_t>(InputIndex::kOutCropsIndex)) {
      auto out_crops_tensor = ms_inputs.at(static_cast<size_t>(InputIndex::kOutCropsIndex));
      if (out_crops_tensor != nullptr && out_crops_tensor->dtype_id() == TypeId::kNumberTypeInt64) {
        // Extract outCrops values from tensor
        auto out_crops_ptr = static_cast<int64_t*>(out_crops_tensor->device_ptr());
        if (out_crops_ptr != nullptr) {
          auto shape = out_crops_tensor->GetShapeVector();
          auto num_elements = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int64_t>());
          out_crops.assign(out_crops_ptr, out_crops_ptr + num_elements);
        }
      }
    }

    return CreateTransDataOpWithParam(inputs, outputs, transdata_type_val, out_crops);
  }

 private:
  bool skip_execution_;  // Flag to skip execution when shape contains 0
};
}  // namespace ms_custom_ops

REG_GRAPH_MODE_OP(trans_data, ms_custom_ops::CustomTransDataOpFuncImpl, ms_custom_ops::CustomTransData);

// =============================================================================
// PYBOOST MODE IMPLEMENTATION
// =============================================================================

#include "internal_pyboost_runner.h"

namespace ms_custom_ops {
class TransDataRunner : public InternalPyboostRunner {
 public:
  using InternalPyboostRunner::InternalPyboostRunner;

  void SetTransDataFormat(const int32_t &transdata_type) { this->transdata_type_ = transdata_type; }
  void SetOutCrops(const std::vector<int64_t> &out_crops) { this->out_crops_ = out_crops; }

 protected:
  internal::InternalOpPtr CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                       const internal::OutputsImmutableInfoList &outputs) override {
    return CreateTransDataOpWithParam(inputs, outputs, this->transdata_type_, this->out_crops_);
  }

 private:
  int32_t transdata_type_{0};
  std::vector<int64_t> out_crops_;
};


ms::Tensor npu_trans_data(const ms::Tensor &input, std::optional<int64_t> transdata_type,
                          std::optional<ms::Tensor> out_crops = std::nullopt) {
  auto op_name = "TransData";
  auto runner = std::make_shared<ms_custom_ops::TransDataRunner>(op_name);
  MS_EXCEPTION_IF_NULL(runner);

  int32_t trans_type = 0;  // Default to FRACTAL_NZ_TO_ND
  if (transdata_type.has_value()) {
    trans_type = static_cast<int32_t>(transdata_type.value());
    runner->SetTransDataFormat(trans_type);
  }

  // Set outCrops if provided - extract from tensor
  std::vector<int64_t> out_crops_vec;
  if (out_crops.has_value()) {
    auto out_crops_tensor = out_crops.value();
    auto tensor_ptr = out_crops_tensor.tensor();
    if (tensor_ptr != nullptr && tensor_ptr->data_type() == mindspore::kNumberTypeInt64) {
      auto data_ptr = static_cast<int64_t*>(tensor_ptr->data_c());
      if (data_ptr != nullptr) {
        auto num_elements = out_crops_tensor.numel();
        out_crops_vec.assign(data_ptr, data_ptr + num_elements);
        runner->SetOutCrops(out_crops_vec);
      }
    }
  }

  // Setup the runner with all parameters (including hash calculation)
  runner->Setup(op_name, input, transdata_type, out_crops);

  // Calculate correct output shape based on transdata type and data type
  // For FRACTAL_NZ_TO_ND with outCrops, use outCrops to determine output shape
  std::vector<int64_t> output_shape;
  if (trans_type == static_cast<int32_t>(TransDataFormat::FRACTAL_NZ_TO_ND) && !out_crops_vec.empty() && out_crops_vec.size() >= 2) {
    // Use outCrops to restore original ND shape
    auto input_shape = input.shape();
    output_shape = {input_shape[0], out_crops_vec[0], out_crops_vec[1]};  // [batch, height, width]
  } else {
    // Use default calculation for ND_TO_FRACTAL_NZ or when outCrops not provided
    output_shape = CalculateTransDataOutputShape(input.shape(), trans_type, input.data_type());
  }
  auto output = ms::Tensor(input.data_type(), output_shape);

  // Create input and output tensors
  std::vector<ms::Tensor> inputs = {input};
  std::vector<ms::Tensor> outputs = {output};
  runner->GetOrCreateKernel(inputs, outputs);
  runner->Run(inputs, outputs);
  return output;
}
}  // namespace ms_custom_ops

auto pyboost_trans_data(const ms::Tensor &input, std::optional<int64_t> transdata_type,
                        std::optional<ms::Tensor> out_crops = std::nullopt) {
  return ms::pynative::PyboostRunner::Call<1>(ms_custom_ops::npu_trans_data, input, transdata_type, out_crops);
}

MS_CUSTOM_OPS_EXTENSION_MODULE(m) {
  m.def("trans_data", &pyboost_trans_data, "Trans Data", pybind11::arg("input"),
        pybind11::arg("transdata_type") = std::nullopt,
        pybind11::arg("out_crops") = std::nullopt);
}