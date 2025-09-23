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
#ifndef MS_CUSTOM_OPS_ADAPTER_LOADER_H_
#define MS_CUSTOM_OPS_ADAPTER_LOADER_H_

#include <memory>
#include <string>
#include <mutex>
#include "lib/plugin/ascend/ms_kernels_internal/internal_kernel/include/internal.h"
#include "mindspore/core/include/utils/log_adapter.h"

namespace ms_custom_ops {

// Forward declarations
class AdapterInternalOp;
using AdapterInternalOpPtr = std::shared_ptr<AdapterInternalOp>;

/**
 * @brief Adapter loader using factory pattern instead of symbol mapping
 * 
 * This class replaces the complex dynamic symbol resolution approach
 * with MindSpore's proven factory pattern approach.
 */
class AdapterLoader {
public:
    static AdapterLoader& GetInstance();
    
    // Initialize adapter (lazy loading)
    bool Initialize();
    
    // Create operation using factory interface
    AdapterInternalOpPtr CreateOp(const std::string &op_name,
                                  const mindspore::internal::InputsImmutableInfoList &inputs,
                                  const mindspore::internal::OutputsImmutableInfoList &outputs, const void *param,
                                  const std::string &kernel_name);

    // Check if adapter is loaded
    bool IsLoaded() const { return loaded_; }
    
    // Cleanup
    void Cleanup();

private:
    AdapterLoader() = default;
    ~AdapterLoader();
    
    // Non-copyable
    AdapterLoader(const AdapterLoader&) = delete;
    AdapterLoader& operator=(const AdapterLoader&) = delete;
    
    // Load adapter library
    bool LoadAdapter();
    
    // Function pointers for adapter interface
    typedef int (*InitAdapterFunc)();
    typedef void* (*CreateOpFunc)(const char*, const void*, int, const void*, int, 
                                 const void*, int, const char*);
    typedef int (*InitOpFunc)(void*);
    typedef int (*UpdateParamFunc)(void*, const void*);
    typedef int (*LaunchOpFunc)(void*, const void**, int, const void**, int,
                               const void**, int, void*, const char*);
    typedef int (*GetWorkspaceSizesFunc)(void*, size_t*, int);
    typedef size_t (*GetTilingSizeFunc)(void*);
    typedef int (*TilingFunc)(void*, void*, void**);
    typedef int (*SetTilingInfoFunc)(void*, void*);
    typedef void (*ReleaseOpFunc)(void*);
    
    std::mutex mutex_;
    bool loaded_ = false;
    void* adapter_handle_ = nullptr;
    
    // Adapter function pointers
    InitAdapterFunc init_adapter_func_ = nullptr;
    CreateOpFunc create_op_func_ = nullptr;
    InitOpFunc init_op_func_ = nullptr;
    UpdateParamFunc update_param_func_ = nullptr;
    LaunchOpFunc launch_op_func_ = nullptr;
    GetWorkspaceSizesFunc get_workspace_sizes_func_ = nullptr;
    GetTilingSizeFunc get_tiling_size_func_ = nullptr;
    TilingFunc tiling_func_ = nullptr;
    SetTilingInfoFunc set_tiling_info_func_ = nullptr;
    ReleaseOpFunc release_op_func_ = nullptr;
    
    friend class AdapterInternalOp;
};

/**
 * @brief Wrapper for internal operations using adapter interface
 */
class AdapterInternalOp {
public:
    AdapterInternalOp(void* op_handle, AdapterLoader* loader)
        : op_handle_(op_handle), loader_(loader) {}
    
    ~AdapterInternalOp();
    
    // Operation interface
    mindspore::internal::InternalStatus Init();
    mindspore::internal::InternalStatus UpdateParam(const void *param);
    mindspore::internal::InternalStatus UpdateShape(const mindspore::internal::ShapeInfoList &inputs_shape,
                                                   const mindspore::internal::ShapeInfoList &outputs_shape);
    mindspore::internal::InternalStatus Launch(const mindspore::internal::InputsAddrList &inputs,
                                               const mindspore::internal::OutputsAddrList &outputs,
                                               const mindspore::internal::WsAddrList &workspace, void *stream_ptr,
                                               const std::string &kernel_name);
    std::vector<size_t> GetWorkspaceSize();
    size_t GetTilingSize();
    mindspore::internal::InternalStatus Tiling(void *host_addr, mindspore::internal::HostRunInfoPtr *host_run_info_ptr);
    void SetTilingInfo(const std::shared_ptr<mindspore::internal::TilingInfo> &tiling_info);

private:
    void* op_handle_;
    AdapterLoader* loader_;
};

} // namespace ms_custom_ops

// Convenience macros for operation creation
#define CALL_ADAPTER_OP(FUNC_NAME, PARAM_TYPE, inputs_param, outputs_param, param_obj, op_name) \
    ({ \
        auto& loader = ms_custom_ops::AdapterLoader::GetInstance(); \
        if (!loader.Initialize()) { \
            MS_LOG(EXCEPTION) << "Failed to initialize adapter loader"; \
        } \
        loader.CreateOp(#FUNC_NAME, inputs_param, outputs_param, \
                       static_cast<const void*>(&param_obj), op_name); \
    })

#endif // MS_CUSTOM_OPS_ADAPTER_LOADER_H_