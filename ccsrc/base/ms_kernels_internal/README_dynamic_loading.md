# ms_kernels_internal 动态加载功能

本文档介绍了如何使用dlopen动态加载ms_kernels_internal库，分别在图模式和Pyboost模式中进行调用。

## 概述

为了实现单例延迟初始化需求，我们实现了使用dlopen动态加载ms_kernels_internal库的功能。这种实现方式有以下优点：

1. **延迟加载**：库只在需要时才被加载，减少了启动时间和内存占用
2. **灵活性**：可以在运行时决定是否加载库，而不是在编译时静态链接
3. **精简设计**：直接在原有类上修改，不引入新的基类，实现更加简洁

## 架构设计

### 核心组件

1. **InternalKernelsLoader**：负责使用dlopen动态加载ms_kernels_internal库，并获取所需的函数指针
2. **InternalKernelMod**：修改后的图模式内核模块，直接使用动态加载功能
3. **InternalPyboostRunner**：修改后的Pyboost模式运行器，直接使用动态加载功能

### 类图

```
+------------------------+       +------------------------+       +-------------------------+
| InternalKernelsLoader |       | InternalKernelMod      |       | InternalPyboostRunner  |
+------------------------+       +------------------------+       +-------------------------+
| - library_handle_      |       | - internal_op_          |       | - internal_op_          |
| - is_loaded_           |       | - internal_inputs_shape_|       | - op_key_               |
+------------------------+       | - internal_outputs_shape|       | - tiling_key_           |
| + Initialize()         |       +------------------------+       | - hash_map_             |
| + LoadLibrary()        |       | + Init()                |       +-------------------------+
| + GetFunctionPointer() |       | + Resize()              |       | + Setup()               |
| + CreateInternalOp()  |       | + Launch()              |       | + GetOrCreateKernel()   |
| + Calc...Hash()        |       +------------------------+       | + LaunchKernel()        |
+------------------------+                                        +-------------------------+
          ^                                                                ^
          |                                                                |
          +----------------------------------------------------------------+
```

## 使用方法

### 1. 初始化动态加载

在使用动态加载功能之前，需要先初始化InternalKernelsLoader：

```cpp
#include "internal_kernels_loader.h"

// 获取单例
auto &loader = InternalKernelsLoader::GetInstance();

// 初始化动态加载
if (!loader.Initialize()) {
    MS_LOG(ERROR) << "Failed to initialize dynamic loader";
    return -1;
}
```

### 2. 图模式下的使用

使用修改后的InternalKernelMod类：

```cpp
#include "internal_kernel_mod.h"

// 创建内核模块
auto kernel_mod = std::make_shared<ms_custom_ops::InternalKernelMod>();

// 正常使用内核模块
std::vector<KernelTensor *> inputs = ...;
std::vector<KernelTensor *> outputs = ...;

// 初始化
if (!kernel_mod->Init(inputs, outputs)) {
    MS_LOG(ERROR) << "Failed to initialize kernel";
    return -1;
}

// 调整大小
if (kernel_mod->Resize(inputs, outputs) != KRET_OK) {
    MS_LOG(ERROR) << "Failed to resize kernel";
    return -1;
}

// 启动内核
std::vector<KernelTensor *> workspace = ...;
void *stream_ptr = ...;
if (!kernel_mod->Launch(inputs, workspace, outputs, stream_ptr)) {
    MS_LOG(ERROR) << "Failed to launch kernel";
    return -1;
}
```

### 3. Pyboost模式下的使用

使用修改后的InternalPyboostRunner类：

```cpp
#include "internal_pyboost_runner.h"

// 创建运行器
auto runner = std::make_shared<ms_custom_ops::InternalPyboostRunner>();

// 设置操作名称和参数
std::string op_name = "your_op_name";
runner->Setup(op_name, args...);

// 准备输入输出张量
TensorList inputs = ...;
TensorList outputs = ...;

// 获取或创建内核
runner->GetOrCreateKernel(inputs, outputs);

// 启动内核
runner->LaunchKernel();
```

## 示例代码

完整的示例代码请参考 `dynamic_loading_example.cc` 文件。

## 编译和运行

### 编译要求

1. 支持C++17标准的编译器
2. 支持dlopen的操作系统（如Linux）
3. ms_kernels_internal库的动态链接库文件（libmindspore_internal_kernels.so）

### 编译步骤

1. 确保ms_kernels_internal库的动态链接库文件在系统路径中，或设置LD_LIBRARY_PATH环境变量

```bash
export LD_LIBRARY_PATH=/path/to/ms_kernels_internal/lib:$LD_LIBRARY_PATH
```

2. 编译示例代码

```bash
cd /home/lmy/custom_op/akg/ccsrc/base/ms_kernels_internal
g++ -std=c++17 -I./include -L./lib -o dynamic_loading_example dynamic_loading_example.cc -ldl -lmindspore_internal_kernels
```

3. 运行示例

```bash
./dynamic_loading_example
```

## 注意事项

1. **库路径**：确保ms_kernels_internal库的动态链接库文件在系统路径中，或通过LD_LIBRARY_PATH环境变量指定
2. **线程安全**：SimpleDynamicLoader是线程安全的，可以在多线程环境中使用
3. **错误处理**：在使用动态加载功能时，务必检查返回值
4. **资源释放**：动态加载的库会在程序退出时自动释放

## 故障排除

### 常见错误

1. "Failed to load library: ..."
   - 检查库文件是否存在
   - 检查LD_LIBRARY_PATH环境变量是否正确设置
   - 检查库文件的权限

2. "Failed to get function pointer: ..."
   - 检查库文件版本是否正确
   - 检查函数名称是否正确

3. "Function call failed: ..."
   - 检查函数参数是否正确
   - 检查库文件是否正确初始化

### 调试方法

1. 检查库加载状态

```cpp
auto &loader = ms_custom_ops::InternalKernelsLoader::GetInstance();
MS_LOG(INFO) << "Library loaded: " << loader.IsInitialized();
```

## 总结

通过使用dlopen动态加载ms_kernels_internal库，我们实现了单例延迟初始化需求，提供了更灵活的使用方式。这种实现方式直接在原有类上修改，不引入新的基类，实现更加简洁，符合精简版的设计要求。