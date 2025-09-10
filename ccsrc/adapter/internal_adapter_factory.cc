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

#include "internal_adapter_factory.h"
#include <cstring>
#include <iostream>

namespace ms_custom_ops {

// InternalOpFactory Implementation
InternalOpFactory& InternalOpFactory::GetInstance() {
    static InternalOpFactory instance;
    return instance;
}

void InternalOpFactory::RegisterOpCreator(const std::string& op_name, OpCreator creator) {
    std::lock_guard<std::mutex> lock(mutex_);
    op_creators_[op_name] = creator;
    std::cout << "[Adapter] Registered operation: " << op_name << std::endl;
}

std::shared_ptr<mindspore::internal::InternalOp> InternalOpFactory::CreateOp(
  const std::string &op_name, const mindspore::internal::InputsImmutableInfoList &inputs,
  const mindspore::internal::OutputsImmutableInfoList &outputs, const void *param, const std::string &kernel_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = op_creators_.find(op_name);
  if (it == op_creators_.end()) {
    std::cerr << "[Adapter] Operation not registered: " << op_name << std::endl;
    return nullptr;
  }

  try {
    return it->second(inputs, outputs, param, kernel_name);
  } catch (const std::exception &e) {
    std::cerr << "[Adapter] Failed to create operation " << op_name << ": " << e.what() << std::endl;
    return nullptr;
  }
}

bool InternalOpFactory::IsRegistered(const std::string& op_name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return op_creators_.find(op_name) != op_creators_.end();
}

void InternalOpFactory::Initialize() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (initialized_) {
        return;
    }
    
    RegisterAllOps();
    initialized_ = true;
    std::cout << "[Adapter] Factory initialized with " << op_creators_.size() << " operations" << std::endl;
}

void InternalOpFactory::RegisterAllOps() {
    // Register ApplyRotaryPosEmb operation
    RegisterOpCreator(
      "CreateApplyRotaryPosEmbOp",
      [](const mindspore::internal::InputsImmutableInfoList &inputs,
         const mindspore::internal::OutputsImmutableInfoList &outputs, const void *param,
         const std::string &kernel_name) -> std::shared_ptr<mindspore::internal::InternalOp> {
        const auto *typed_param = static_cast<const mindspore::internal::ApplyRotaryPosEmbParam *>(param);
        return mindspore::internal::CreateApplyRotaryPosEmbOp(inputs, outputs, *typed_param, kernel_name);
      });

    // Register MlaPreprocess operation
    RegisterOpCreator("CreateMlaPreprocessOp",
                      [](const mindspore::internal::InputsImmutableInfoList &inputs,
                         const mindspore::internal::OutputsImmutableInfoList &outputs, const void *param,
                         const std::string &kernel_name) -> std::shared_ptr<mindspore::internal::InternalOp> {
                        const auto *typed_param = static_cast<const mindspore::internal::MlaPreprocessParam *>(param);
                        return mindspore::internal::CreateMlaPreprocessOp(inputs, outputs, *typed_param, kernel_name);
                      });

    // TODO: Add more operations as needed
}

// OpHandleManager Implementation
OpHandleManager& OpHandleManager::GetInstance() {
    static OpHandleManager instance;
    return instance;
}

void *OpHandleManager::RegisterOp(std::shared_ptr<mindspore::internal::InternalOp> op) {
  std::lock_guard<std::mutex> lock(mutex_);
  void *handle = reinterpret_cast<void *>(next_handle_id_++);
  op_registry_[handle] = op;
  return handle;
}

std::shared_ptr<mindspore::internal::InternalOp> OpHandleManager::GetOp(void *handle) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = op_registry_.find(handle);
  return (it != op_registry_.end()) ? it->second : nullptr;
}

void OpHandleManager::UnregisterOp(void* handle) {
    std::lock_guard<std::mutex> lock(mutex_);
    op_registry_.erase(handle);
}

} // namespace ms_custom_ops

// C Interface Implementation
extern "C" {

int InitInternalAdapter() {
    try {
        ms_custom_ops::InternalOpFactory::GetInstance().Initialize();
        std::cout << "[Adapter] Internal adapter initialized successfully" << std::endl;
        return 0;
    } catch (const std::exception& e) {
      std::cerr << "[Adapter] Failed to initialize adapter: " << e.what() << std::endl;
      return -1;
    }
}

void* CreateInternalOp(
    const char* op_name,
    const void* inputs_data, int inputs_size,
    const void* outputs_data, int outputs_size,
    const void* param_data, int param_size,
    const char* kernel_name) {
    
    if (!op_name || !kernel_name) {
      std::cerr << "[Adapter] Invalid parameters: op_name or kernel_name is null" << std::endl;
      return nullptr;
    }
    
    try {
        // For now, create empty input/output lists
        // In a real implementation, you would deserialize inputs_data and outputs_data
        mindspore::internal::InputsImmutableInfoList inputs;
        mindspore::internal::OutputsImmutableInfoList outputs;

        auto op = ms_custom_ops::InternalOpFactory::GetInstance().CreateOp(
            op_name, inputs, outputs, param_data, kernel_name);
        
        if (!op) {
            return nullptr;
        }
        
        return ms_custom_ops::OpHandleManager::GetInstance().RegisterOp(op);
    } catch (const std::exception& e) {
      std::cerr << "[Adapter] Failed to create operation " << op_name << ": " << e.what() << std::endl;
      return nullptr;
    }
}

int InitOp(void* handle) {
    if (!handle) {
        return -1;
    }
    
    try {
        auto op = ms_custom_ops::OpHandleManager::GetInstance().GetOp(handle);
        if (!op) {
            return -1;
        }
        
        auto status = op->Init();
        return (status == mindspore::internal::kInternalOk) ? 0 : -1;
    } catch (const std::exception& e) {
      std::cerr << "[Adapter] Failed to initialize operation: " << e.what() << std::endl;
      return -1;
    }
}

int UpdateOpParam(void* handle, const void* param) {
    if (!handle || !param) {
        return -1;
    }
    
    try {
        auto op = ms_custom_ops::OpHandleManager::GetInstance().GetOp(handle);
        if (!op) {
            return -1;
        }
        
        auto status = op->UpdateParam(param);
        return (status == mindspore::internal::kInternalOk) ? 0 : -1;
    } catch (const std::exception& e) {
      std::cerr << "[Adapter] Failed to update parameters: " << e.what() << std::endl;
      return -1;
    }
}

int LaunchOp(void* handle,
            const void** inputs, int input_count,
            const void** outputs, int output_count,
            const void** workspace, int workspace_count,
            void* stream_ptr, const char* kernel_name) {
    
    if (!handle || !inputs || !outputs || !kernel_name) {
        return -1;
    }
    
    try {
        auto op = ms_custom_ops::OpHandleManager::GetInstance().GetOp(handle);
        if (!op) {
            return -1;
        }
        
        // Convert C arrays to vectors
        mindspore::internal::InputsAddrList input_addrs;
        for (int i = 0; i < input_count; ++i) {
            input_addrs.push_back(const_cast<void*>(inputs[i]));
        }

        mindspore::internal::OutputsAddrList output_addrs;
        for (int i = 0; i < output_count; ++i) {
            output_addrs.push_back(const_cast<void*>(outputs[i]));
        }

        mindspore::internal::WsAddrList workspace_addrs;
        for (int i = 0; i < workspace_count; ++i) {
            workspace_addrs.push_back(const_cast<void*>(workspace[i]));
        }
        
        auto status = op->Launch(input_addrs, output_addrs, workspace_addrs, stream_ptr, kernel_name);
        return (status == mindspore::internal::kInternalOk) ? 0 : -1;
    } catch (const std::exception& e) {
      std::cerr << "[Adapter] Failed to launch operation: " << e.what() << std::endl;
      return -1;
    }
}

int GetWorkspaceSizes(void* handle, size_t* sizes, int max_count) {
    if (!handle || !sizes || max_count <= 0) {
        return -1;
    }
    
    try {
        auto op = ms_custom_ops::OpHandleManager::GetInstance().GetOp(handle);
        if (!op) {
            return -1;
        }
        
        auto workspace_sizes = op->GetWorkspaceSize();
        int count = std::min(static_cast<int>(workspace_sizes.size()), max_count);
        
        for (int i = 0; i < count; ++i) {
            sizes[i] = workspace_sizes[i];
        }
        
        return count;
    } catch (const std::exception& e) {
      std::cerr << "[Adapter] Failed to get workspace sizes: " << e.what() << std::endl;
      return -1;
    }
}

size_t GetTilingSize(void* handle) {
    if (!handle) {
        return 0;
    }
    
    try {
        auto op = ms_custom_ops::OpHandleManager::GetInstance().GetOp(handle);
        if (!op) {
            return 0;
        }
        
        return op->GetTilingSize();
    } catch (const std::exception& e) {
        std::cerr << "[Adapter] Failed to get tiling size: " << e.what() << std::endl;
        return 0;
    }
}

int Tiling(void* handle, void* host_addr, void** host_run_info_ptr) {
    if (!handle || !host_addr || !host_run_info_ptr) {
        return -1;
    }
    
    try {
        auto op = ms_custom_ops::OpHandleManager::GetInstance().GetOp(handle);
        if (!op) {
            return -1;
        }
        
        mindspore::internal::HostRunInfoPtr* typed_ptr = 
            reinterpret_cast<mindspore::internal::HostRunInfoPtr*>(host_run_info_ptr);
        
        auto status = op->Tiling(host_addr, typed_ptr);
        return (status == mindspore::internal::kInternalOk) ? 0 : -1;
    } catch (const std::exception& e) {
        std::cerr << "[Adapter] Failed to perform tiling: " << e.what() << std::endl;
        return -1;
    }
}

int SetTilingInfo(void* handle, void* tiling_info) {
    if (!handle || !tiling_info) {
        return -1;
    }
    
    try {
        auto op = ms_custom_ops::OpHandleManager::GetInstance().GetOp(handle);
        if (!op) {
            return -1;
        }
        
        // Convert void* back to shared_ptr<TilingInfo>
        auto typed_tiling_info = 
            std::shared_ptr<mindspore::internal::TilingInfo>(
                static_cast<mindspore::internal::TilingInfo*>(tiling_info),
                [](mindspore::internal::TilingInfo*){});  // Empty deleter since we don't own this
        
        op->SetTilingInfo(typed_tiling_info);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Adapter] Failed to set tiling info: " << e.what() << std::endl;
        return -1;
    }
}

void ReleaseOp(void* handle) {
    if (handle) {
        ms_custom_ops::OpHandleManager::GetInstance().UnregisterOp(handle);
    }
}

} // extern "C"