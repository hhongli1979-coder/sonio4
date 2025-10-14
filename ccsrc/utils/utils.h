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

#ifndef __MS_CUSTOM_OPS_CCSRC_UTILS_UTILS_H__
#define __MS_CUSTOM_OPS_CCSRC_UTILS_UTILS_H__

#include <cstdint>
#include <string>
#include <vector>
#include "mindspore/include/custom_op_api.h"

namespace ms_custom_ops {
  constexpr size_t kIndex0{0};
  constexpr size_t kIndex1{1};
  constexpr size_t kIndex2{2};
  constexpr size_t kIndex3{3};
  constexpr size_t kIndex4{4};
  constexpr size_t kIndex5{5};
  constexpr size_t kIndex6{6};
  constexpr size_t kIndex7{7};
  constexpr size_t kIndex8{8};
  constexpr size_t kIndex9{9};
  constexpr size_t kDim0{0};
  constexpr size_t kDim1{1};
  constexpr size_t kDim2{2};
  constexpr size_t kDim3{3};
  constexpr size_t kDim4{4};
  constexpr size_t kDim5{5};
// Helper function to convert optional tensor to tensor or empty tensor
inline ms::Tensor GetTensorOrEmpty(const std::optional<ms::Tensor> &opt_tensor) {
  return opt_tensor.has_value() ? opt_tensor.value() : ms::Tensor();
}

inline void *GetHostDataPtr(const ms::Tensor &tensor) {
  auto tensor_ptr = tensor.tensor();
  MS_EXCEPTION_IF_NULL(tensor_ptr);
  return tensor_ptr->data_c();
}

template <typename T, mindspore::TypeId DATA_TYPE>
T *GetRawPtr(const ms::Tensor &tensor, const std::string &op_name, const std::string &tensor_name) {
  if (tensor.data_type() != DATA_TYPE) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", the data_type of " << tensor_name << " must be " << DATA_TYPE
                      << ", but got: " << tensor.data_type();
  }

  auto ptr = GetHostDataPtr(tensor);
  if (ptr == nullptr) {
    MS_LOG(EXCEPTION) << "For " << op_name << ", the data ptr of " << tensor_name << " can not be nullptr.";
  }
  return reinterpret_cast<T *>(ptr);
}

template <typename T, mindspore::TypeId DATA_TYPE>
inline std::vector<T> GetVectorFromTensor(const ms::Tensor &tensor, const std::string &op_name,
                                          const std::string &tensor_name) {
  auto vptr = GetRawPtr<T, DATA_TYPE>(tensor, op_name, tensor_name);
  return std::vector<T>(vptr, vptr + tensor.numel());
}

template <typename T>
T GetValueFromTensor(const ms::Tensor &tensor, const std::string &op_name, const std::string &tensor_name) {
  if constexpr (std::is_same_v<T, std::vector<int32_t>>) {
    return GetVectorFromTensor<int32_t, mindspore::kNumberTypeInt32>(tensor, op_name, tensor_name);
  }

  if constexpr (std::is_same_v<T, std::vector<int64_t>>) {
    return GetVectorFromTensor<int32_t, mindspore::kNumberTypeInt64>(tensor, op_name, tensor_name);
  }

  MS_LOG(EXCEPTION) << "Not implemented. op_name: " << op_name << ", tensor_name: " << tensor_name
                    << ", type: " << typeid(T).name();
}

// TransData format conversion types
enum class TransDataFormat : int32_t {
  FRACTAL_NZ_TO_ND = 0,
  ND_TO_FRACTAL_NZ = 1,
};

// Calculate output shape for TransData format conversion operations
inline std::vector<int64_t> CalculateTransDataOutputShape(const std::vector<int64_t> &input_shape,
                                                          int32_t transdata_type, const mindspore::TypeId &data_type) {
  if (transdata_type == static_cast<int32_t>(TransDataFormat::FRACTAL_NZ_TO_ND)) {
    return input_shape;
  } else if (transdata_type == static_cast<int32_t>(TransDataFormat::ND_TO_FRACTAL_NZ)) {
    auto output_shape = input_shape;

    // Alignment based on data type: int8 uses 32-byte, fp16/bf16 use 16-byte
    int64_t nz_align = 16;  // Default for fp16/bf16
    if (data_type == mindspore::kNumberTypeInt8 || data_type == mindspore::kNumberTypeUInt8) {
      nz_align = 32;  // int8 requires 32-byte alignment
    }
    const int64_t default_align = 16;  // Height dimension alignment

    if (output_shape.size() >= 2) {
      // Pad height dimension to alignment boundary
      output_shape[1] = ((output_shape[1] + default_align - 1) / default_align) * default_align;
    }
    if (output_shape.size() >= 3) {
      // Pad width dimension to alignment boundary
      output_shape[2] = ((output_shape[2] + nz_align - 1) / nz_align) * nz_align;
    }

    return output_shape;
  } else {
    return input_shape;
  }
}
}  // namespace ms_custom_ops

#endif  // __MS_CUSTOM_OPS_CCSRC_UTILS_UTILS_H__
