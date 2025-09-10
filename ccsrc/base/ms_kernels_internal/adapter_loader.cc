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

#include "adapter_loader.h"
#include <dlfcn.h>
#include <iostream>
#include <sys/stat.h>
#include "mindspore/core/include/utils/log_adapter.h"

namespace ms_custom_ops {

AdapterLoader& AdapterLoader::GetInstance() {
    static AdapterLoader instance;
    return instance;
}

AdapterLoader::~AdapterLoader() {
    Cleanup();
}

bool AdapterLoader::Initialize() {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (loaded_) {
        return true;
    }
    
    MS_LOG(INFO) << "Initializing adapter loader with factory pattern";
    
    if (!LoadAdapter()) {
        MS_LOG(ERROR) << "Failed to load adapter library";
        return false;
    }
    
    // Initialize the adapter factory
    if (init_adapter_func_ && init_adapter_func_() != 0) {
        MS_LOG(ERROR) << "Failed to initialize adapter factory";
        return false;
    }
    
    loaded_ = true;
    MS_LOG(INFO) << "Adapter loader initialized successfully";
    return true;
}

bool AdapterLoader::LoadAdapter() {
    std::vector<std::string> search_paths;
    
    // Method 1: Use dladdr to get current library path (similar to MindSpore)
    Dl_info dl_info;
    if (dladdr(reinterpret_cast<void*>(&AdapterLoader::LoadAdapter), &dl_info) != 0) {
        std::string cur_so_path = dl_info.dli_fname;
        auto pos = cur_so_path.find_last_of('/');
        if (pos != std::string::npos) {
            std::string so_dir = cur_so_path.substr(0, pos);
            search_paths.push_back(so_dir + "/libms_custom_ops_adapter.so");
            MS_LOG(INFO) << "Current library path: " << cur_so_path << ", searching in: " << so_dir;
        }
    }
    
    // Method 2: Query Python for ms_custom_ops package location
    std::string python_cmd = "python3 -c \"import ms_custom_ops; import os; print(os.path.dirname(ms_custom_ops.__file__))\" 2>/dev/null";
    FILE* pipe = popen(python_cmd.c_str(), "r");
    if (pipe) {
        char buffer[256];
        if (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
            std::string package_path(buffer);
            // Remove trailing newline
            if (!package_path.empty() && package_path.back() == '\n') {
                package_path.pop_back();
            }
            search_paths.push_back(package_path + "/libms_custom_ops_adapter.so");
            MS_LOG(INFO) << "Python package path: " << package_path;
        }
        pclose(pipe);
    }
    
    // Method 3: Fallback paths
    search_paths.push_back("./libms_custom_ops_adapter.so");
    search_paths.push_back("../libms_custom_ops_adapter.so");
    
    std::string adapter_path;
    for (const auto& path : search_paths) {
        struct stat buffer;
        if (stat(path.c_str(), &buffer) == 0) {
            adapter_path = path;
            break;
        }
    }
    
    if (adapter_path.empty()) {
        MS_LOG(ERROR) << "Cannot find libms_custom_ops_adapter.so in any of the search paths:";
        for (const auto& path : search_paths) {
            MS_LOG(ERROR) << "  " << path;
        }
        return false;
    }
    
    MS_LOG(INFO) << "Loading adapter from: " << adapter_path;
    
    // Load adapter library
    adapter_handle_ = dlopen(adapter_path.c_str(), RTLD_LAZY);
    if (!adapter_handle_) {
        MS_LOG(ERROR) << "Failed to load adapter library: " << dlerror();
        return false;
    }
    
    // Load function symbols
    init_adapter_func_ = reinterpret_cast<InitAdapterFunc>(
        dlsym(adapter_handle_, "InitInternalAdapter"));
    create_op_func_ = reinterpret_cast<CreateOpFunc>(
        dlsym(adapter_handle_, "CreateInternalOp"));
    init_op_func_ = reinterpret_cast<InitOpFunc>(
        dlsym(adapter_handle_, "InitOp"));
    update_param_func_ = reinterpret_cast<UpdateParamFunc>(
        dlsym(adapter_handle_, "UpdateOpParam"));
    launch_op_func_ = reinterpret_cast<LaunchOpFunc>(
        dlsym(adapter_handle_, "LaunchOp"));
    get_workspace_sizes_func_ = reinterpret_cast<GetWorkspaceSizesFunc>(
        dlsym(adapter_handle_, "GetWorkspaceSizes"));
    get_tiling_size_func_ = reinterpret_cast<GetTilingSizeFunc>(
        dlsym(adapter_handle_, "GetTilingSize"));
    tiling_func_ = reinterpret_cast<TilingFunc>(
        dlsym(adapter_handle_, "Tiling"));
    set_tiling_info_func_ = reinterpret_cast<SetTilingInfoFunc>(
        dlsym(adapter_handle_, "SetTilingInfo"));
    release_op_func_ = reinterpret_cast<ReleaseOpFunc>(
        dlsym(adapter_handle_, "ReleaseOp"));
    
    // Check if all functions are loaded
    if (!init_adapter_func_ || !create_op_func_ || !init_op_func_ ||
        !update_param_func_ || !launch_op_func_ || !get_workspace_sizes_func_ ||
        !get_tiling_size_func_ || !tiling_func_ || !set_tiling_info_func_ || !release_op_func_) {
        MS_LOG(ERROR) << "Failed to load all adapter functions";
        return false;
    }
    
    MS_LOG(INFO) << "Adapter library loaded successfully";
    return true;
}

AdapterInternalOpPtr AdapterLoader::CreateOp(
    const std::string& op_name,
    const mindspore::internal::InputsImmutableInfoList& inputs,
    const mindspore::internal::OutputsImmutableInfoList& outputs,
    const void* param,
    const std::string& kernel_name) {
    
    if (!Initialize()) {
        MS_LOG(ERROR) << "Adapter not initialized";
        return nullptr;
    }
    
    // Serialize inputs and outputs (simplified for now)
    // In a real implementation, you would properly serialize the data structures
    const void* inputs_data = nullptr;
    int inputs_size = 0;
    const void* outputs_data = nullptr;
    int outputs_size = 0;
    int param_size = 0; // This should be calculated based on the actual parameter type
    
    void* op_handle = create_op_func_(
        op_name.c_str(),
        inputs_data, inputs_size,
        outputs_data, outputs_size,
        param, param_size,
        kernel_name.c_str());
    
    if (!op_handle) {
        MS_LOG(ERROR) << "Failed to create operation: " << op_name;
        return nullptr;
    }
    
    MS_LOG(INFO) << "Created operation: " << op_name;
    return std::make_shared<AdapterInternalOp>(op_handle, this);
}

void AdapterLoader::Cleanup() {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (adapter_handle_) {
        dlclose(adapter_handle_);
        adapter_handle_ = nullptr;
    }
    
    loaded_ = false;
    
    // Clear function pointers
    init_adapter_func_ = nullptr;
    create_op_func_ = nullptr;
    init_op_func_ = nullptr;
    update_param_func_ = nullptr;
    launch_op_func_ = nullptr;
    get_workspace_sizes_func_ = nullptr;
    get_tiling_size_func_ = nullptr;
    tiling_func_ = nullptr;
    set_tiling_info_func_ = nullptr;
    release_op_func_ = nullptr;
}

// AdapterInternalOp Implementation
AdapterInternalOp::~AdapterInternalOp() {
    if (op_handle_ && loader_ && loader_->release_op_func_) {
        loader_->release_op_func_(op_handle_);
    }
}

mindspore::internal::InternalStatus AdapterInternalOp::Init() {
    if (!loader_ || !loader_->init_op_func_) {
      return static_cast<mindspore::internal::InternalStatus>(-1);
    }
    
    int result = loader_->init_op_func_(op_handle_);
    return (result == 0) ? mindspore::internal::kInternalOk : static_cast<mindspore::internal::InternalStatus>(-1);
}

mindspore::internal::InternalStatus AdapterInternalOp::UpdateParam(const void* param) {
    if (!loader_ || !loader_->update_param_func_) {
      return static_cast<mindspore::internal::InternalStatus>(-1);
    }
    
    int result = loader_->update_param_func_(op_handle_, param);
    return (result == 0) ? mindspore::internal::kInternalOk : static_cast<mindspore::internal::InternalStatus>(-1);
}

mindspore::internal::InternalStatus AdapterInternalOp::UpdateShape(
    const mindspore::internal::ShapeInfoList& inputs_shape,
    const mindspore::internal::ShapeInfoList& outputs_shape) {
    // For now, return success as shape updates may not be required by all operations
    // The underlying operation may handle dynamic shapes automatically
    return mindspore::internal::kInternalOk;
}

mindspore::internal::InternalStatus AdapterInternalOp::Launch(
    const mindspore::internal::InputsAddrList& inputs,
    const mindspore::internal::OutputsAddrList& outputs,
    const mindspore::internal::WsAddrList& workspace,
    void* stream_ptr,
    const std::string& kernel_name) {
    
    if (!loader_ || !loader_->launch_op_func_) {
      return static_cast<mindspore::internal::InternalStatus>(-1);
    }
    
    // Convert vectors to C arrays
    std::vector<const void*> input_ptrs(inputs.begin(), inputs.end());
    std::vector<const void*> output_ptrs(outputs.begin(), outputs.end());
    std::vector<const void*> workspace_ptrs(workspace.begin(), workspace.end());
    
    int result = loader_->launch_op_func_(
        op_handle_,
        input_ptrs.data(), static_cast<int>(input_ptrs.size()),
        output_ptrs.data(), static_cast<int>(output_ptrs.size()),
        workspace_ptrs.data(), static_cast<int>(workspace_ptrs.size()),
        stream_ptr,
        kernel_name.c_str());

    return (result == 0) ? mindspore::internal::kInternalOk : static_cast<mindspore::internal::InternalStatus>(-1);
}

std::vector<size_t> AdapterInternalOp::GetWorkspaceSize() {
    if (!loader_ || !loader_->get_workspace_sizes_func_) {
        return {};
    }
    
    constexpr int max_workspaces = 16;
    size_t sizes[max_workspaces];
    
    int count = loader_->get_workspace_sizes_func_(op_handle_, sizes, max_workspaces);
    if (count <= 0) {
        return {};
    }
    
    return std::vector<size_t>(sizes, sizes + count);
}

size_t AdapterInternalOp::GetTilingSize() {
    if (!loader_ || !loader_->get_tiling_size_func_) {
        return 0;
    }
    
    return loader_->get_tiling_size_func_(op_handle_);
}

mindspore::internal::InternalStatus AdapterInternalOp::Tiling(void *host_addr, mindspore::internal::HostRunInfoPtr *host_run_info_ptr) {
    if (!loader_ || !loader_->tiling_func_) {
        return static_cast<mindspore::internal::InternalStatus>(-1);
    }
    
    int result = loader_->tiling_func_(op_handle_, host_addr, reinterpret_cast<void**>(host_run_info_ptr));
    return (result == 0) ? mindspore::internal::kInternalOk : static_cast<mindspore::internal::InternalStatus>(-1);
}

void AdapterInternalOp::SetTilingInfo(const std::shared_ptr<mindspore::internal::TilingInfo> &tiling_info) {
    if (!loader_ || !loader_->set_tiling_info_func_) {
        MS_LOG(WARNING) << "SetTilingInfo function not available in adapter";
        return;
    }
    
    // Convert TilingInfo to void pointer for the C interface
    loader_->set_tiling_info_func_(op_handle_, static_cast<void*>(tiling_info.get()));
}

} // namespace ms_custom_ops