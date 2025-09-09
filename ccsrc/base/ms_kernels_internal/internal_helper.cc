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

#include "internal_helper.h"

#include <set>
#include <unordered_map>
#include <vector>
#include "mindspore/ccsrc/include/runtime/hardware_abstract/kernel_base/kernel_build_info.h"
#include "mindspore/ccsrc/include/runtime/hardware_abstract/kernel_base/kernel_info.h"
#include "mindspore/ccsrc/include/common/utils/anfalgo.h"
#include "mindspore/core/include/mindapi/base/type_id.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/math_op_name.h"
#include "mindspore/ops/op_def/nn_optimizer_op_name.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/core/include/utils/log_adapter.h"

namespace ms_custom_ops {
mindspore::internal::DataType TransInternalDataType(TypeId ms_type) {
  static const std::unordered_map<TypeId, mindspore::internal::DataType> kMSTypeToInternalType = {
    {kNumberTypeFloat16, mindspore::internal::DataType::kTypeFloat16},
    {kNumberTypeBFloat16, mindspore::internal::DataType::kTypeBF16},
    {kNumberTypeFloat32, mindspore::internal::DataType::kTypeFloat32},
    {kNumberTypeDouble, mindspore::internal::DataType::kTypeFloat64},
    {kNumberTypeInt32, mindspore::internal::DataType::kTypeInt32},
    {kNumberTypeUInt32, mindspore::internal::DataType::kTypeUint32},
    {kNumberTypeInt16, mindspore::internal::DataType::kTypeInt16},
    {kNumberTypeUInt16, mindspore::internal::DataType::kTypeUint16},
    {kNumberTypeInt8, mindspore::internal::DataType::kTypeInt8},
    {kNumberTypeUInt8, mindspore::internal::DataType::kTypeUint8},
    {kNumberTypeInt64, mindspore::internal::DataType::kTypeInt64},
    {kNumberTypeUInt64, mindspore::internal::DataType::kTypeUint64},
    {kNumberTypeBool, mindspore::internal::DataType::kTypeBool},
  };

  auto iter = kMSTypeToInternalType.find(ms_type);
  if (iter == kMSTypeToInternalType.end()) {
    MS_LOG(INFO) << "Type " << ms_type << " is not supported in Internal";
    return mindspore::internal::DataType::kTypeUnknown;
  }

  return iter->second;
}

mindspore::internal::TensorFormat TransInternalFormat(Format format) {
  static const std::unordered_map<Format, mindspore::internal::TensorFormat> kMSFormatToInternalFormat = {
    {DEFAULT_FORMAT, mindspore::internal::TensorFormat::kFormatND},
    {NCHW, mindspore::internal::TensorFormat::kFormatNCHW},
    {NHWC, mindspore::internal::TensorFormat::kFormatNHWC},
    {ND, mindspore::internal::TensorFormat::kFormatND},
    {NC1HWC0, mindspore::internal::TensorFormat::kFormatNC1HWC0},
    {FRACTAL_NZ, mindspore::internal::TensorFormat::kFormatFRACTAL_NZ},
    {NC1HWC0_C04, mindspore::internal::TensorFormat::kFormatNC1HWC0_C04},
    {NDHWC, mindspore::internal::TensorFormat::kFormatNDHWC},
    {NCDHW, mindspore::internal::TensorFormat::kFormatNCDHW},
    {FRACTAL_Z_3D, mindspore::internal::TensorFormat::kFormatFRACTAL_Z_3D},
  };

  auto iter = kMSFormatToInternalFormat.find(format);
  if (iter == kMSFormatToInternalFormat.end()) {
    MS_LOG(EXCEPTION) << "Format " << format << " is not supported in Internal";
  }

  switch (format) {
    case NCHW:
    case NHWC:
    case NDHWC:
    case NCDHW:
      // some op not support NCHW, NHWC, ... format, current return ND format
      return mindspore::internal::TensorFormat::kFormatND;
    default:
      return iter->second;
  }
}

bool CheckDefaultSupportFormat(const std::string &format) {
  static std::set<std::string> default_support = {kOpFormat_DEFAULT, kOpFormat_ND,    kOpFormat_NCHW,
                                                  kOpFormat_NHWC,    kOpFormat_NDHWC, kOpFormat_NCDHW};
  return default_support.find(format) != default_support.end();
}
}  // namespace ms_custom_ops
