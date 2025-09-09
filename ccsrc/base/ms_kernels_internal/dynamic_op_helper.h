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

#include "adapter_loader.h"
#include "mindspore/core/include/utils/log_adapter.h"

namespace ms_custom_ops {

// Use AdapterInternalOp from adapter_loader.h
using DynamicInternalOp = AdapterInternalOp;
using DynamicInternalOpPtr = AdapterInternalOpPtr;

/**
 * @brief Helper macro for dynamic op creation using factory pattern
 * This replaces the complex symbol resolution with simple factory calls
 */
#define CALL_DYNAMIC_OP_INTERNAL(FUNC_NAME, PARAM_TYPE, inputs_param, outputs_param, param_obj, op_name) \
  ({                                                                                                           \
    auto &loader = AdapterLoader::GetInstance();                                                              \
    if (!loader.Initialize()) {                                                                                \
      MS_LOG(EXCEPTION) << "Failed to initialize adapter loader";                                             \
    }                                                                                                          \
    loader.CreateOp(#FUNC_NAME, inputs_param, outputs_param,                                                  \
                   static_cast<const void*>(&param_obj), op_name);                                            \
  })

}  // namespace ms_custom_ops

#endif  // MS_CUSTOM_OPS_DYNAMIC_OP_HELPER_H_