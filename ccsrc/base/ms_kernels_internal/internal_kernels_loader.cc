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

#include "internal_kernels_loader.h"
#include "dynamic_op_helper.h"
#include "mindspore/core/include/utils/log_adapter.h"
#include <vector>
#include <cstdlib>
#include <unistd.h>
#include <unordered_map>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>

namespace ms_custom_ops {

InternalKernelsLoader::~InternalKernelsLoader() {
  if (library_handle_ != nullptr) {
    dlclose(library_handle_);
    library_handle_ = nullptr;
  }
}

bool InternalKernelsLoader::Initialize() {
  if (initialized_) {
    return true;
  }

  if (!LoadLibrary()) {
    return false;
  }

  // 注意：不再加载通用的CreateInternalOp符号，因为动态库中只有具体的操作创建函数
  // 具体的函数将通过GetOpCreateFunction按需加载
  MS_LOG(INFO) << "Dynamic library loaded successfully, functions will be loaded on demand";

  initialized_ = true;
  return true;
}

bool InternalKernelsLoader::LoadLibrary() {
  // 使用多种路径策略加载库 - 加载真正包含CreateXxxOp函数的libms_kernels_internal.so
  std::vector<std::string> library_paths;
  
  // 1. 标准库路径搜索 (LD_LIBRARY_PATH)
  library_paths.push_back("libms_kernels_internal.so");
  
  // 2. 从环境变量获取MindSpore路径
  const char* ms_path = getenv("MINDSPORE_PATH");
  if (ms_path != nullptr) {
    library_paths.push_back(std::string(ms_path) + "/lib/plugin/ascend/ms_kernels_internal/internal_kernel/lib/libms_kernels_internal.so");
  }
  
  // 3. 运行时Python动态检测MindSpore路径
  std::string runtime_ms_path = GetMindSporePathAtRuntime();
  if (!runtime_ms_path.empty()) {
    library_paths.push_back(runtime_ms_path + "/lib/plugin/ascend/ms_kernels_internal/internal_kernel/lib/libms_kernels_internal.so");
  }

  for (const auto &path : library_paths) {
    library_handle_ = dlopen(path.c_str(), RTLD_LAZY);
    if (library_handle_ != nullptr) {
      MS_LOG(INFO) << "Successfully loaded library from: " << path;
      return true;
    }
    MS_LOG(DEBUG) << "Failed to load from: " << path << " - " << dlerror();
  }

  SetError("Failed to load library from all attempted paths. Last error: " + std::string(dlerror()));
  return false;
}

void *InternalKernelsLoader::GetFunctionPointer(const std::string &symbol_name) {
  if (library_handle_ == nullptr) {
    SetError("Library not loaded");
    return nullptr;
  }

  dlerror();  // 清除之前的错误
  void *func_ptr = dlsym(library_handle_, symbol_name.c_str());
  char *error = dlerror();
  if (error != nullptr) {
    SetError("Failed to get function pointer '" + symbol_name + "': " + std::string(error));
    return nullptr;
  }

  return func_ptr;
}

std::string InternalKernelsLoader::FindMangledSymbol(const std::string &func_name) {
  if (library_handle_ == nullptr) {
    SetError("Library not loaded");
    return "";
  }

  // 缓存符号查找结果
  static std::unordered_map<std::string, std::string> symbol_cache;
  auto cache_it = symbol_cache.find(func_name);
  if (cache_it != symbol_cache.end()) {
    return cache_it->second;
  }

  // 方案1: 尝试已知的符号模式
  dlerror(); // 清除错误
  void* sym = dlsym(library_handle_, func_name.c_str());
  if (sym != nullptr) {
    symbol_cache[func_name] = func_name;
    return func_name;
  }

  // 方案2: 调用外部 nm 命令来获取符号（运行时解析）
  std::string lib_path = GetLibraryPath();
  if (!lib_path.empty()) {
    std::string cmd = "nm -D " + lib_path + " 2>/dev/null | grep '" + func_name + "' | head -1 | awk '{print $3}'";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (pipe) {
      char buffer[1024];
      std::string result;
      while (fgets(buffer, sizeof(buffer), pipe)) {
        result += buffer;
      }
      pclose(pipe);
      
      // 去除换行符
      if (!result.empty() && result.back() == '\n') {
        result.pop_back();
      }
      
      if (!result.empty()) {
        // 验证找到的符号确实存在
        void* test_sym = dlsym(library_handle_, result.c_str());
        if (test_sym != nullptr) {
          symbol_cache[func_name] = result;
          MS_LOG(INFO) << "Found mangled symbol: " << result << " for " << func_name;
          return result;
        }
      }
    }
  }

  MS_LOG(WARNING) << "Failed to find mangled symbol for: " << func_name;
  return "";  // 未找到
}

uint64_t InternalKernelsLoader::CalcInternalOpApiHash(const std::string &op_name) {
  if (!initialized_) {
    SetError("Dynamic loader not initialized");
    return 0;
  }

  if (calc_internal_op_api_hash_func_ == nullptr) {
    SetError("CalcInternalOpApiHash function not available");
    return 0;
  }

  return calc_internal_op_api_hash_func_(op_name);
}

uint64_t InternalKernelsLoader::CalcInternalOpTilingHash(
    const std::string &op_name,
    const std::vector<internal::ShapeInfo> &input_shapes,
    const std::vector<internal::ShapeInfo> &output_shapes) {
  if (!initialized_) {
    SetError("Dynamic loader not initialized");
    return 0;
  }

  if (calc_internal_op_tiling_hash_func_ == nullptr) {
    SetError("CalcInternalOpTilingHash function not available");
    return 0;
  }

  return calc_internal_op_tiling_hash_func_(op_name, input_shapes, output_shapes);
}

std::string InternalKernelsLoader::GetLibraryPath() {
  // 使用 dladdr 获取已加载库的路径
  if (library_handle_ == nullptr) {
    return "";
  }

  // 获取库中任意一个符号的地址信息
  void* symbol_addr = dlsym(library_handle_, "mindspore");  // 尝试一个通用符号
  if (!symbol_addr) {
    // 如果没找到，尝试从 /proc/self/maps 解析
    FILE* maps = fopen("/proc/self/maps", "r");
    if (maps) {
      char line[1024];
      while (fgets(line, sizeof(line), maps)) {
        if (strstr(line, "libms_kernels_internal.so")) {
          char* path = strrchr(line, ' ');
          if (path) {
            path++; // skip space
            char* newline = strchr(path, '\n');
            if (newline) *newline = '\0';
            fclose(maps);
            return std::string(path);
          }
        }
      }
      fclose(maps);
    }
    return "";
  }

  Dl_info info;
  if (dladdr(symbol_addr, &info) && info.dli_fname) {
    return std::string(info.dli_fname);
  }

  return "";
}

std::string InternalKernelsLoader::GetMindSporePathAtRuntime() {
  MS_LOG(DEBUG) << "Attempting to get MindSpore path at runtime";
  
  // 执行Python命令获取MindSpore安装路径
  FILE* pipe = popen("python3 -c \"import mindspore as ms; import os; print(os.path.dirname(ms.__file__))\" 2>/dev/null", "r");
  if (pipe == nullptr) {
    MS_LOG(ERROR) << "Failed to execute python3 command to get MindSpore path";
    return "";
  }
  
  char buffer[512];
  std::string result;
  
  // 读取命令输出
  if (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    result = buffer;
    // 移除换行符
    if (!result.empty() && result.back() == '\n') {
      result.pop_back();
    }
    MS_LOG(DEBUG) << "Python command returned path: " << result;
  } else {
    MS_LOG(ERROR) << "Failed to read output from python3 command";
  }
  
  pclose(pipe);
  
  if (result.empty()) {
    MS_LOG(ERROR) << "Empty result from MindSpore path detection";
    return "";
  }
  
  // 验证路径是否包含mindspore且存在
  if (result.find("mindspore") != std::string::npos) {
    std::string lib_path = result + "/lib/plugin/ascend/ms_kernels_internal/internal_kernel/lib/libms_kernels_internal.so";
    MS_LOG(DEBUG) << "Checking for library at: " << lib_path;
    
    // 检查文件是否存在
    if (access(lib_path.c_str(), F_OK) == 0) {
      MS_LOG(INFO) << "Found MindSpore internal kernels library at: " << lib_path;
      return result;
    } else {
      MS_LOG(ERROR) << "MindSpore internal kernels library not found at: " << lib_path;
    }
  } else {
    MS_LOG(ERROR) << "Invalid MindSpore path (doesn't contain 'mindspore'): " << result;
  }
  
  return "";
}

}  // namespace ms_custom_ops