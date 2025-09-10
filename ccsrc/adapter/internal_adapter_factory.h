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
#ifndef MS_CUSTOM_OPS_INTERNAL_ADAPTER_FACTORY_H_
#define MS_CUSTOM_OPS_INTERNAL_ADAPTER_FACTORY_H_

#include <memory>
#include <string>
#include <unordered_map>
#include <functional>
#include <mutex>

// Safe to include internal headers in adapter layer
#include "lib/plugin/ascend/ms_kernels_internal/internal_kernel/include/internal.h"
#include "lib/plugin/ascend/ms_kernels_internal/internal_kernel/include/internal_op.h"

namespace ms_custom_ops {

/**
 * @brief Factory for creating internal operations using MindSpore's factory pattern
 */
class InternalOpFactory {
public:
 using OpCreator = std::function<std::shared_ptr<mindspore::internal::InternalOp>(
   const mindspore::internal::InputsImmutableInfoList &, const mindspore::internal::OutputsImmutableInfoList &,
   const void *, const std::string &)>;

 static InternalOpFactory &GetInstance();

 // Register operation creator
 void RegisterOpCreator(const std::string &op_name, OpCreator creator);

 // Create operation instance
 std::shared_ptr<mindspore::internal::InternalOp> CreateOp(const std::string &op_name,
                                                           const mindspore::internal::InputsImmutableInfoList &inputs,
                                                           const mindspore::internal::OutputsImmutableInfoList &outputs,
                                                           const void *param, const std::string &kernel_name);

 // Check if operation is registered
 bool IsRegistered(const std::string &op_name) const;

 // Initialize all internal operations
 void Initialize();

private:
    InternalOpFactory() = default;
    ~InternalOpFactory() = default;
    
    // Non-copyable
    InternalOpFactory(const InternalOpFactory&) = delete;
    InternalOpFactory& operator=(const InternalOpFactory&) = delete;
    
    void RegisterAllOps();
    
    mutable std::mutex mutex_;
    bool initialized_ = false;
    std::unordered_map<std::string, OpCreator> op_creators_;
};

/**
 * @brief Operation handle manager for C interface
 */
class OpHandleManager {
public:
    static OpHandleManager& GetInstance();
    
    // Register operation instance and return handle
    void *RegisterOp(std::shared_ptr<mindspore::internal::InternalOp> op);

    // Get operation instance from handle
    std::shared_ptr<mindspore::internal::InternalOp> GetOp(void *handle);

    // Unregister operation handle
    void UnregisterOp(void* handle);

private:
    OpHandleManager() = default;
    ~OpHandleManager() = default;
    
    OpHandleManager(const OpHandleManager&) = delete;
    OpHandleManager& operator=(const OpHandleManager&) = delete;
    
    std::mutex mutex_;
    std::unordered_map<void *, std::shared_ptr<mindspore::internal::InternalOp>> op_registry_;
    uint64_t next_handle_id_ = 1;
};

} // namespace ms_custom_ops

// C interface for dynamic loading
extern "C" {

/**
 * @brief Initialize the adapter factory
 * @return 0 on success, -1 on failure
 */
int InitInternalAdapter();

/**
 * @brief Create internal operation
 * @param op_name Operation name
 * @param inputs_data Serialized input info
 * @param inputs_size Size of input data
 * @param outputs_data Serialized output info  
 * @param outputs_size Size of output data
 * @param param_data Parameter data
 * @param param_size Parameter size
 * @param kernel_name Kernel name
 * @return Operation handle or nullptr on failure
 */
void* CreateInternalOp(
    const char* op_name,
    const void* inputs_data, int inputs_size,
    const void* outputs_data, int outputs_size,
    const void* param_data, int param_size,
    const char* kernel_name);

/**
 * @brief Initialize operation
 * @param handle Operation handle
 * @return 0 on success, -1 on failure
 */
int InitOp(void* handle);

/**
 * @brief Update operation parameters
 * @param handle Operation handle
 * @param param Parameter data
 * @return 0 on success, -1 on failure
 */
int UpdateOpParam(void* handle, const void* param);

/**
 * @brief Launch operation
 * @param handle Operation handle
 * @param inputs Input addresses
 * @param input_count Number of inputs
 * @param outputs Output addresses
 * @param output_count Number of outputs
 * @param workspace Workspace addresses
 * @param workspace_count Number of workspaces
 * @param stream_ptr Stream pointer
 * @param kernel_name Kernel name
 * @return 0 on success, -1 on failure
 */
int LaunchOp(void* handle,
            const void** inputs, int input_count,
            const void** outputs, int output_count,
            const void** workspace, int workspace_count,
            void* stream_ptr, const char* kernel_name);

/**
 * @brief Get workspace sizes
 * @param handle Operation handle
 * @param sizes Output array for sizes
 * @param max_count Maximum number of sizes
 * @return Number of sizes returned
 */
int GetWorkspaceSizes(void* handle, size_t* sizes, int max_count);

/**
 * @brief Get tiling size
 * @param handle Operation handle
 * @return Tiling size
 */
size_t GetTilingSize(void* handle);

/**
 * @brief Perform tiling operation
 * @param handle Operation handle
 * @param host_addr Host memory address for tiling
 * @param host_run_info_ptr Pointer to host run info pointer
 * @return 0 on success, -1 on failure
 */
int Tiling(void* handle, void* host_addr, void** host_run_info_ptr);

/**
 * @brief Set tiling info
 * @param handle Operation handle
 * @param tiling_info Tiling info pointer
 * @return 0 on success, -1 on failure
 */
int SetTilingInfo(void* handle, void* tiling_info);

/**
 * @brief Release operation
 * @param handle Operation handle
 */
void ReleaseOp(void* handle);

} // extern "C"

#endif // MS_CUSTOM_OPS_INTERNAL_ADAPTER_FACTORY_H_