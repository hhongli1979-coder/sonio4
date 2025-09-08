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
#ifndef MS_CUSTOM_OPS_DYNAMIC_OP_HELPER_H_
#define MS_CUSTOM_OPS_DYNAMIC_OP_HELPER_H_

#include "internal_kernels_loader.h"
#include "lib/plugin/ascend/ms_kernels_internal/internal_kernel/include/internal.h"
#include "mindspore/core/include/utils/log_adapter.h"

namespace ms_custom_ops {

// Forward declare for wrapper functions  
class DynamicInternalOp;
using DynamicInternalOpPtr = std::shared_ptr<DynamicInternalOp>;

/**
 * @brief Get mangled symbol name for C++ function
 * @param func_name Function name (e.g., "CreateApplyRotaryPosEmbOp")
 * @return Mangled symbol name
 */
std::string GetMangledSymbolName(const std::string &func_name);

/**
 * @brief Dynamic wrapper for InternalOp that uses function pointers
 */
class DynamicInternalOp {
public:
  DynamicInternalOp(std::shared_ptr<internal::InternalOp> op_ptr) : op_ptr_(op_ptr) {}
  
  // Method wrappers - will be implemented using dynamic function calls
  internal::InternalStatus Init();
  internal::InternalStatus UpdateParam(const void* param);
  internal::InternalStatus UpdateShape(const internal::ShapeInfoList &inputs_shape, 
                                      const internal::ShapeInfoList &outputs_shape);
  size_t GetTilingSize();
  internal::InternalStatus Tiling(internal::RawHostAddr host_ptr, internal::HostRunInfoPtr *run_info_ptr);
  void SetTilingInfo(const internal::TilingInfoPtr& tiling_info);
  std::vector<size_t> GetWorkspaceSize();
  internal::InternalStatus Launch(const internal::InputsAddrList& inputs,
                                 const internal::OutputsAddrList& outputs, 
                                 const internal::WsAddrList& workspace,
                                 void* stream_ptr, const std::string& kernel_name);


 private:
  std::shared_ptr<internal::InternalOp> op_ptr_;  // Smart pointer to the real InternalOp
};

/**
 * @brief Helper macro for dynamic op creation - returns DynamicInternalOpPtr
 */
#define CALL_DYNAMIC_OP_INTERNAL(FUNC_NAME, PARAM_TYPE, inputs_param, outputs_param, ...)                      \
  ({                                                                                                           \
    auto &loader = InternalKernelsLoader::GetInstance();                                                       \
    typedef std::shared_ptr<internal::InternalOp> (*FUNC_NAME##_Type)(                                         \
      const internal::InputsImmutableInfoList &, const internal::OutputsImmutableInfoList &,                   \
      const internal::PARAM_TYPE &, const std::string &);                                                      \
    std::string mangled_name = GetMangledSymbolName(#FUNC_NAME);                                               \
    auto create_func = loader.GetOpCreateFunction<FUNC_NAME##_Type>(mangled_name);                             \
    DynamicInternalOpPtr result = nullptr;                                                                     \
    if (!create_func) {                                                                                        \
      MS_LOG(EXCEPTION) << "Failed to load " << #FUNC_NAME << " function with mangled name: " << mangled_name; \
    } else {                                                                                                   \
      auto op_ptr = create_func(inputs_param, outputs_param, __VA_ARGS__);                                     \
      if (op_ptr) {                                                                                            \
        result = std::make_shared<DynamicInternalOp>(op_ptr);                                                  \
      }                                                                                                        \
    }                                                                                                          \
    result;                                                                                                    \
  })

}  // namespace ms_custom_ops

#endif  // MS_CUSTOM_OPS_DYNAMIC_OP_HELPER_H_