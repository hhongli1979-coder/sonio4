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

#ifndef MS_CUSTOM_OPS_SIMPLE_DYNAMIC_LOADER_H
#define MS_CUSTOM_OPS_SIMPLE_DYNAMIC_LOADER_H

#include <dlfcn.h>
#include <string>
#include <memory>
#include <vector>
#include <map>
#include "lib/plugin/ascend/ms_kernels_internal/internal_kernel/include/internal.h"

namespace ms_custom_ops {

using namespace mindspore;

class DynamicInternalOp;
using DynamicInternalOpPtr = std::shared_ptr<DynamicInternalOp>;

typedef uint64_t (*CalcInternalOpApiHashFunc)(const std::string &op_name);

typedef uint64_t (*CalcInternalOpTilingHashFunc)(const std::string &op_name,
                                                 const std::vector<internal::ShapeInfo> &input_shapes,
                                                 const std::vector<internal::ShapeInfo> &output_shapes);

/**
 * @brief 简单的动态加载器类，用于加载ms_kernels_internal库
 */
class InternalKernelsLoader {
 public:
  static InternalKernelsLoader &GetInstance() {
    static InternalKernelsLoader instance;
    return instance;
  }

  /**
   * @brief 初始化动态加载器
   * @return true 成功，false 失败
   */
  bool Initialize();

  /**
   * @brief 检查是否已初始化
   * @return true 已初始化，false 未初始化
   */
  bool IsInitialized() const { return initialized_; }

  /**
   * @brief 获取错误信息
   * @return 错误信息
   */
  const std::string &GetLastError() const { return last_error_; }


  /**
   * @brief 计算内部操作API哈希值
   * @param op_name 操作名称
   * @return 哈希值
   */
  uint64_t CalcInternalOpApiHash(const std::string &op_name);

  /**
   * @brief 计算内部操作Tiling哈希值
   * @param op_name 操作名称
   * @param input_shapes 输入形状列表
   * @param output_shapes 输出形状列表
   * @return 哈希值
   */
  uint64_t CalcInternalOpTilingHash(const std::string &op_name,
                                    const std::vector<internal::ShapeInfo> &input_shapes,
                                    const std::vector<internal::ShapeInfo> &output_shapes);

  /**
   * @brief 获取特定操作创建函数指针
   * @param op_name 操作名称 (如 "CreateAsdReshapeAndCacheOp")
   * @return 函数指针，失败返回nullptr
   */
  template <typename FuncType>
  FuncType GetOpCreateFunction(const std::string &op_name) {
    if (!initialized_ && !Initialize()) {
      return nullptr;
    }
    return reinterpret_cast<FuncType>(GetFunctionPointer(op_name));
  }

  /**
   * @brief 获取函数指针
   * @param symbol_name 符号名称
   * @return 函数指针
   */
  void *GetFunctionPointer(const std::string &symbol_name);

  /**
   * @brief 通过模式匹配查找mangled符号名
   * @param func_name 函数名 (如 "CreateApplyRotaryPosEmbOp")
   * @return mangled符号名，找不到返回空字符串
   */
  std::string FindMangledSymbol(const std::string &func_name);

 private:
  InternalKernelsLoader() = default;
  ~InternalKernelsLoader();
  InternalKernelsLoader(const InternalKernelsLoader &) = delete;
  InternalKernelsLoader &operator=(const InternalKernelsLoader &) = delete;

  /**
   * @brief 加载库
   * @return true 成功，false 失败
   */
  bool LoadLibrary();

  /**
   * @brief 运行时获取MindSpore安装路径
   * @return MindSpore安装路径，失败返回空字符串
   */
  std::string GetMindSporePathAtRuntime();

  /**
   * @brief 获取当前加载库的文件路径
   * @return 库文件路径，失败返回空字符串
   */
  std::string GetLibraryPath();

  /**
   * @brief 设置错误信息
   * @param error 错误信息
   */
  void SetError(const std::string &error) { last_error_ = error; }

  void *library_handle_ = nullptr;
  bool initialized_ = false;
  std::string last_error_;
  
  // 函数指针
  CalcInternalOpApiHashFunc calc_internal_op_api_hash_func_ = nullptr;
  CalcInternalOpTilingHashFunc calc_internal_op_tiling_hash_func_ = nullptr;
};

}  // namespace ms_custom_ops

#endif  // MS_CUSTOM_OPS_SIMPLE_DYNAMIC_LOADER_H