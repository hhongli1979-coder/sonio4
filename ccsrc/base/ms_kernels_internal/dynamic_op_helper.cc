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

#include "dynamic_op_helper.h"
#include <unordered_map>

namespace ms_custom_ops {

// DynamicInternalOp implementation - direct method calls to InternalOp smart pointer

internal::InternalStatus DynamicInternalOp::Init() {
  if (!op_ptr_) {
    MS_LOG(ERROR) << "InternalOp pointer is null";
    return internal::kInternalError;
  }
  
  // 使用mangled符号直接调用C++方法，避免编译时依赖
  auto& loader = InternalKernelsLoader::GetInstance();
  typedef internal::InternalStatus (*InitFunc)(void*);
  std::string mangled_name = "_ZN9mindspore8internal10InternalOp4InitEv";
  auto init_func = loader.GetOpCreateFunction<InitFunc>(mangled_name);
  
  if (!init_func) {
    MS_LOG(ERROR) << "Failed to load InternalOp::Init function via mangled symbol: " << mangled_name;
    return internal::kInternalError;
  }
  
  return init_func(op_ptr_.get());  // 传递裸指针给C++方法
}

internal::InternalStatus DynamicInternalOp::UpdateParam(const void* param) {
  if (!op_ptr_) {
    MS_LOG(ERROR) << "InternalOp pointer is null";
    return internal::kInternalError;
  }
  
  // 使用mangled符号直接调用C++方法
  auto& loader = InternalKernelsLoader::GetInstance();
  typedef internal::InternalStatus (*UpdateParamFunc)(void*, const void*);
  std::string mangled_name = "_ZN9mindspore8internal10InternalOp11UpdateParamEPKv";
  auto update_func = loader.GetOpCreateFunction<UpdateParamFunc>(mangled_name);
  
  if (!update_func) {
    MS_LOG(ERROR) << "Failed to load InternalOp::UpdateParam function via mangled symbol: " << mangled_name;
    return internal::kInternalError;
  }
  
  return update_func(op_ptr_.get(), param);
}

internal::InternalStatus DynamicInternalOp::UpdateShape(const internal::ShapeInfoList &inputs_shape, 
                                                       const internal::ShapeInfoList &outputs_shape) {
  if (!op_ptr_) {
    MS_LOG(ERROR) << "InternalOp pointer is null";
    return internal::kInternalError;
  }
  
  // 使用mangled符号直接调用C++方法
  auto& loader = InternalKernelsLoader::GetInstance();
  typedef internal::InternalStatus (*UpdateShapeFunc)(void*, const std::vector<std::vector<long>>&, const std::vector<std::vector<long>>&);
  std::string mangled_name = "_ZN9mindspore8internal10InternalOp11UpdateShapeERKSt6vectorIS2_IlSaIlEESaIS4_EES8_";
  auto update_shape_func = loader.GetOpCreateFunction<UpdateShapeFunc>(mangled_name);
  
  if (!update_shape_func) {
    MS_LOG(ERROR) << "Failed to load InternalOp::UpdateShape function via mangled symbol: " << mangled_name;
    return internal::kInternalError;
  }
  
  return update_shape_func(op_ptr_.get(), inputs_shape, outputs_shape);
}

size_t DynamicInternalOp::GetTilingSize() {
  if (!op_ptr_) {
    MS_LOG(ERROR) << "InternalOp pointer is null";
    return 0;
  }
  
  auto& loader = InternalKernelsLoader::GetInstance();
  typedef size_t (*GetTilingSizeFunc)(void*);
  
  // Try to find GetTilingSize method via mangled symbol
  std::string mangled_name = "_ZN9mindspore8internal10InternalOp13GetTilingSizeEv";
  auto get_tiling_size_func = loader.GetOpCreateFunction<GetTilingSizeFunc>(mangled_name);
  
  if (get_tiling_size_func) {
    return get_tiling_size_func(op_ptr_.get());
  }
  
  MS_LOG(WARNING) << "GetTilingSize: mangled symbol not found, returning default size 1024";
  return 1024; // Return a reasonable default instead of 0
}

internal::InternalStatus DynamicInternalOp::Tiling(internal::RawHostAddr host_ptr,
                                                   internal::HostRunInfoPtr *run_info_ptr) {
  if (!op_ptr_) {
    MS_LOG(ERROR) << "InternalOp pointer is null";
    return internal::kInternalError;
  }
  
  // 使用mangled符号直接调用C++方法
  auto& loader = InternalKernelsLoader::GetInstance();
  typedef internal::InternalStatus (*TilingFunc)(void*, void*, internal::HostRunInfoPtr*);
  std::string mangled_name = "_ZN9mindspore8internal10InternalOp6TilingEPvPSt10shared_ptrINS0_11HostRunInfoEE";
  auto tiling_func = loader.GetOpCreateFunction<TilingFunc>(mangled_name);
  
  if (!tiling_func) {
    MS_LOG(ERROR) << "Failed to load InternalOp::Tiling function via mangled symbol: " << mangled_name;
    return internal::kInternalError;
  }
  
  return tiling_func(op_ptr_.get(), host_ptr, run_info_ptr);
}

void DynamicInternalOp::SetTilingInfo(const internal::TilingInfoPtr& tiling_info) {
  if (!op_ptr_) {
    MS_LOG(ERROR) << "InternalOp pointer is null";
    return;
  }
  
  // 使用mangled符号直接调用C++方法
  auto& loader = InternalKernelsLoader::GetInstance();
  typedef void (*SetTilingInfoFunc)(void*, const internal::TilingInfoPtr&);
  std::string mangled_name = "_ZN9mindspore8internal10InternalOp13SetTilingInfoERKSt10shared_ptrINS0_10TilingInfoEE";
  auto set_tiling_func = loader.GetOpCreateFunction<SetTilingInfoFunc>(mangled_name);
  
  if (!set_tiling_func) {
    MS_LOG(ERROR) << "Failed to load InternalOp::SetTilingInfo function via mangled symbol: " << mangled_name;
    return;
  }
  
  set_tiling_func(op_ptr_.get(), tiling_info);
}

std::vector<size_t> DynamicInternalOp::GetWorkspaceSize() {
  if (!op_ptr_) {
    MS_LOG(ERROR) << "InternalOp pointer is null";
    return {};
  }
  
  auto& loader = InternalKernelsLoader::GetInstance();
  typedef std::vector<size_t> (*GetWorkspaceSizeFunc)(void*);
  
  // Try to find GetWorkspaceSize method via mangled symbol
  std::string mangled_name = "_ZN9mindspore8internal10InternalOp16GetWorkspaceSizeEv";
  auto get_workspace_size_func = loader.GetOpCreateFunction<GetWorkspaceSizeFunc>(mangled_name);
  
  if (get_workspace_size_func) {
    return get_workspace_size_func(op_ptr_.get());
  }
  
  MS_LOG(WARNING) << "GetWorkspaceSize: mangled symbol not found, returning empty vector";
  return {};
}

internal::InternalStatus DynamicInternalOp::Launch(const internal::InputsAddrList& inputs,
                                                   const internal::OutputsAddrList& outputs, 
                                                   const internal::WsAddrList& workspace,
                                                   void* stream_ptr, const std::string& kernel_name) {
  if (!op_ptr_) {
    MS_LOG(ERROR) << "InternalOp pointer is null";
    return internal::kInternalError;
  }
  
  // 使用mangled符号直接调用C++方法
  auto& loader = InternalKernelsLoader::GetInstance();
  typedef internal::InternalStatus (*LaunchFunc)(void*, const std::vector<void*>&, const std::vector<void*>&, 
                                                 const std::vector<void*>&, void*, const std::string&);
  std::string mangled_name = "_ZN9mindspore8internal10InternalOp6LaunchERKSt6vectorIPvSaIS3_EES7_S7_S3_RKSs";
  auto launch_func = loader.GetOpCreateFunction<LaunchFunc>(mangled_name);
  
  if (!launch_func) {
    MS_LOG(ERROR) << "Failed to load InternalOp::Launch function via mangled symbol: " << mangled_name;
    return internal::kInternalError;
  }
  
  return launch_func(op_ptr_.get(), inputs, outputs, workspace, stream_ptr, kernel_name);
}

std::string GetMangledSymbolName(const std::string& func_name) {
  // Try to find symbol by pattern matching in the loaded library
  auto& loader = InternalKernelsLoader::GetInstance();
  
  // First try direct name lookup (in case library has extern "C" wrappers)
  void* direct_symbol = loader.GetFunctionPointer(func_name);
  if (direct_symbol) {
    return func_name;
  }
  
  // If direct lookup fails, search for mangled symbols containing the function name
  std::string mangled_symbol = loader.FindMangledSymbol(func_name);
  if (!mangled_symbol.empty()) {
    return mangled_symbol;
  }
  
  MS_LOG(WARNING) << "No symbol found for: " << func_name;
  return func_name;
}

}  // namespace ms_custom_ops