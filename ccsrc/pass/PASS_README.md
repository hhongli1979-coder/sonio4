# MindSpore Pass 自动注册机制

本文档详细描述了基于 MindSpore 框架的 Pass 自动注册机制，该机制通过编译时自动注册和运行时动态加载，实现 Pass 的解耦管理和高效集成。

## 概述

### Pass 自动注册机制

Pass 自动注册机制通过静态初始化在 Pass 类定义时自动注册，插件只需要从注册表获取所有已注册的 Pass：

```cpp
void RegisterPasses(std::shared_ptr<PassManager> pass_manager) override {
  // 获取所有已注册的 Pass 工厂函数
  auto& registry = PassRegistry::Instance();
  auto factories = registry.GetAllPasses();

  // 创建并注册所有 Pass 实例
  for (const auto& factory : factories) {
    auto pass = factory();
    if (pass) {
      pass_manager->AddPass(pass);
    }
  }
}
```

## 核心架构

### 架构总览

```
┌─────────────────────────────────────────────────────────────┐
│                MindSpore 深度学习框架                        │
│                                                             │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐  │
│  │ GraphCompiler   │  │CustomPassExecutor│ │GraphOptimizer│ │
│  └─────────────────┘  └─────────────────┘  └─────────────┘  │
│                              │                              │
│                              ▼                              │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐  │
│  │CustomPassPlugin│  │CustomPassPlugin │  │  动态加载   │ │
│  │   Manager       │  │   Interface     │  │  机制       │ │
│  └─────────────────┘  └─────────────────┘  └─────────────┘  │
│                              │                              │
│                              ▼                              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                Pass 自动注册系统                             │
│                                                             │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐  │
│  │  PassRegistry   │  │ REGISTER_PASS   │  │  编译时     │ │
│  │  全局注册表     │  │ 自动注册宏      │  │  静态初始化 │ │
│  └─────────────────┘  └─────────────────┘  └─────────────┘  │
│                              │                              │
│                              ▼                              │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐  │
│  │ReplaceAddNFusion│  │AddRmsNormFusion │  │自定义Pass   │ │
│  │     Pass        │  │     Pass        │  │   实现      │ │
│  └─────────────────┘  └─────────────────┘  └─────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 架构层次说明

1. **框架层**: MindSpore 核心框架，包含 GraphCompiler、CustomPassExecutor、GraphOptimizer
2. **插件系统层**: CustomPassPluginManager、CustomPassPlugin接口、动态加载机制
3. **自动注册层**: PassRegistry全局注册表、REGISTER_PASS宏、编译时静态初始化
4. **Pass实现层**: 具体的优化 Pass，如 ReplaceAddNFusion、AddRmsNormFusion 等

### 接口集成方式

MindSpore 与 MS Custom Ops 的接口结合主要通过以下关键接口实现：

```
MindSpore Framework                    MS Custom Ops Plugin
┌─────────────────────┐              ┌─────────────────────┐
│  GraphOptimizer     │◄────────────►│  CustomPassPlugin  │
│  PassManager        │◄────────────►│  RegisterPasses()  │
│  PatternToPatternPass│◄───────────►│  PassRegistry      │
│  IR (AnfNode, FuncGraph)│◄────────►│  Pattern Matching  │
└─────────────────────┘              └─────────────────────┘
```

### MindSpore 框架调用位置

自定义 Pass 执行系统在 MindSpore 框架中的统一调用位置：

#### 统一执行入口

在 `mindspore/ccsrc/runtime/core/graph_scheduler/base/graph_compiler.cc` 中：

```cpp
// 位置：GraphCompiler::PreprocessBeforeCompileGraph 方法
void GraphCompiler::PreprocessBeforeCompileGraph(const KernelGraphPtr &kernel_graph) {
  // ... 前置处理 ...

  opt::OptimizationWithoutBackend(kernel_graph);  // 通用优化pass

  // Execute custom passes - 统一调用入口
  std::string device_target = GetDeviceNameByType(device_context->GetDeviceType());
  std::transform(device_target.begin(), device_target.end(), device_target.begin(), ::tolower);
  opt::CustomPassExecutor::ExecuteCustomPasses(kernel_graph, device_target);  // 🎯 统一执行入口

  // Unify the MindIR, must be before of the kernel_graph optimization.
  auto kernel_executor = device_context->GetKernelExecutor();
  if (kernel_executor != nullptr) {
    kernel_executor->AddMindIRPass(kernel_graph);    // MindIR统一化pass
  }

  // ... 后续处理 ...
}
```

#### CustomPassExecutor 实现

在 `mindspore/ccsrc/backend/common/custom_pass/custom_pass_executor.cc` 中：

```cpp
void CustomPassExecutor::ExecuteCustomPasses(const KernelGraphPtr &graph, const std::string &device_target) {
  MS_EXCEPTION_IF_NULL(graph);
  PROF_START(CustomOptimization);

  MS_LOG(INFO) << "start custom optimization. device: " << device_target
               << ", graph id: " << graph->graph_id();

  // 创建图优化器
  auto opt = std::make_shared<GraphOptimizer>();

  // 获取插件管理器并注册设备特定Pass
  auto &plugin_manager = CustomPassPluginManager::GetInstance();
  plugin_manager.RegisterPassesToOptimizer(opt, device_target);

  // 执行优化
  (void)opt->Optimize(graph);

  MS_LOG(INFO) << "end custom optimization. device: " << device_target
               << ", graph id: " << graph->graph_id();
  PROF_END(CustomOptimization);
}
```

### 调用流程说明

1. **触发时机**：在图编译预处理阶段，位于通用优化之后、MindIR统一化之前
2. **统一入口**：所有设备类型都通过`CustomPassExecutor::ExecuteCustomPasses`统一处理
3. **设备适配**：自动获取设备类型并转换为小写字符串传递
4. **插件管理**：通过`CustomPassPluginManager`统一管理所有插件和Pass注册

## 插件系统运作机制

### 插件管理器生命周期

`CustomPassPluginManager` 是插件系统的核心管理者：

```cpp
// 单例模式获取插件管理器
auto &plugin_manager = mindspore::opt::CustomPassPluginManager::GetInstance();

// 插件加载
bool success = plugin_manager.LoadPlugin("/path/to/plugin.so", "PassName", "device");

// Pass 注册到优化器
plugin_manager.RegisterPassesToOptimizer(optimizer, "device");

// 插件卸载
plugin_manager.UnloadPlugin("PluginName");
```

### 插件加载过程

#### 1. 动态库加载

```cpp
// CustomPassPluginManager::LoadPlugin 内部流程
void *handle = dlopen(plugin_path.c_str(), RTLD_LAZY);
if (!handle) {
    MS_LOG(ERROR) << "Failed to load plugin: " << dlerror();
    return false;
}
```

#### 2. 符号解析

```cpp
// 获取导出函数指针
CreatePluginFunc create_func = (CreatePluginFunc)dlsym(handle, "CreatePlugin");
if (!create_func) {
    MS_LOG(ERROR) << "Failed to find CreatePlugin symbol";
    return false;
}
```

#### 3. 插件实例化

```cpp
// 创建插件实例
auto plugin = std::shared_ptr<CustomPassPlugin>(create_func());
if (!plugin) {
    MS_LOG(ERROR) << "Failed to create plugin instance";
    return false;
}
```

#### 4. 插件初始化

```cpp
// 初始化插件
if (!plugin->Initialize()) {
    MS_LOG(ERROR) << "Failed to initialize plugin";
    return false;
}
```

### Pass 注册和执行流程

#### 1. 自动注册机制

Pass 通过 `REGISTER_PASS` 宏在编译时自动注册到全局注册表：

```cpp
// 在 Pass 头文件中添加注册宏
REGISTER_PASS(MyCustomPass)

// 宏展开后的实际代码
static bool MyCustomPass_registered = []() {
    auto factory = []() -> std::shared_ptr<mindspore::opt::Pass> {
        return std::make_shared<MyCustomPass>();
    };
    mindspore::opt::PassRegistry::Instance().RegisterPass(factory);
    mindspore::opt::PassRegistry::Instance().RegisterNamedPass("MyCustomPass", factory);
    return true;
}();
```

#### 2. 插件Pass发现和创建流程

```cpp
// RegisterPassesToOptimizer 内部实现
void CustomPassPluginManager::RegisterPassesToOptimizer(
    std::shared_ptr<GraphOptimizer> optimizer, const std::string &device) {

    // 遍历所有已加载的插件
    for (const auto &plugin_pair : plugins_) {
        auto plugin_info = plugin_pair.second.get();
        auto plugin = plugin_info->plugin;

        // 检查插件是否启用
        if (!plugin->IsEnabled()) {
            continue;
        }

        // 获取插件提供的所有Pass名称
        auto available_passes = plugin->GetAvailablePassNames();

        // 为每个Pass创建实例并添加到优化器
        for (const auto &pass_name : available_passes) {
            auto pass = plugin->CreatePass(pass_name);
            if (pass) {
                // 将Pass直接添加到GraphOptimizer
                optimizer->AddPass(pass);
                MS_LOG(INFO) << "Added pass '" << pass_name << "' from plugin: " << plugin->GetPluginName();
            }
        }
    }
}
```

#### 3. Pass 执行流程

```cpp
// GraphOptimizer::Optimize 执行过程
bool GraphOptimizer::Optimize(const FuncGraphPtr &func_graph) {
    // 遍历所有 PassManager
    for (auto &pass_manager : pass_managers_) {
        // 执行 PassManager 中的所有 Pass
        if (!pass_manager->Run(func_graph)) {
            MS_LOG(ERROR) << "Failed to run pass manager";
            return false;
        }
    }
    return true;
}

// PassManager::Run 执行过程
bool PassManager::Run(const FuncGraphPtr &func_graph) {
    // 遍历所有 Pass
    for (auto &pass : passes_) {
        // 执行单个 Pass
        auto result = pass->Run(func_graph, func_graph->get_return());
        if (!result) {
            MS_LOG(ERROR) << "Failed to run pass: " << pass->name();
            return false;
        }
    }
    return true;
}
```

### 设备适配机制

Custom Pass系统通过设备标识符实现跨平台支持：

```cpp
// CustomPassExecutor 中的设备适配
void CustomPassExecutor::ExecuteCustomPasses(const KernelGraphPtr &graph, const std::string &device_target) {
    // 自动获取设备类型并转换为标准格式
    // device_target 可能为: "ascend", "gpu", "cpu" 等

    auto &plugin_manager = CustomPassPluginManager::GetInstance();

    // 插件管理器根据设备类型筛选和注册相应的Pass
    plugin_manager.RegisterPassesToOptimizer(opt, device_target);

    // 所有设备类型使用统一的优化流程
    (void)opt->Optimize(graph);
}
```

**设备支持**:
- **Ascend**: 昇腾NPU设备
- **GPU**: NVIDIA GPU设备
- **CPU**: x86/ARM CPU设备
- **All**: 通用Pass，适用于所有设备

### 插件生命周期管理

插件系统采用简化的生命周期管理：

#### 1. 插件基本接口

```cpp
// 简化的插件接口
class CustomPassPlugin {
    virtual std::string GetPluginName() const = 0;
    virtual std::vector<std::string> GetAvailablePassNames() const = 0;
    virtual std::shared_ptr<Pass> CreatePass(const std::string &pass_name) const = 0;
    virtual bool IsEnabled() const { return true; }  // 默认启用
};
```

#### 2. 自动资源管理

```cpp
// 插件信息结构中的RAII资源管理
struct PluginInfo {
    std::string plugin_name;
    std::shared_ptr<CustomPassPlugin> plugin;
    std::shared_ptr<LibraryHandle> shared_handle;  // 自动清理动态库

    ~PluginInfo() { CleanupResources(); }  // 自动资源清理
};
```

#### 3. 动态库管理

```cpp
// RAII动态库句柄管理
struct LibraryHandle {
    void *handle;
    explicit LibraryHandle(void *h) : handle(h) {}
    ~LibraryHandle() {
        if (handle) {
            auto &manager = CustomPassPluginManager::GetInstance();
            manager.CloseDynamicLibrary(handle);
        }
    }
};
```


## 核心组件设计

### 1. PassRegistry (pass_registry.h/cc)

全局注册表，管理所有已注册的 Pass：

#### 核心接口设计

```cpp
// 注册新的 Pass
void RegisterPass(PassFactory factory);

// 获取所有已注册的 Pass 工厂函数
std::vector<PassFactory> GetAllPasses() const;

// 清空注册表
void Clear();
```

#### 实现设计

```cpp
// Pass 工厂函数类型定义
using PassFactory = std::function<std::shared_ptr<Pass>()>;

// 单例模式实现
class PassRegistry {
 public:
  static PassRegistry& Instance() {
    static PassRegistry instance;
    return instance;
  }

 private:
  PassRegistry() = default;
  std::vector<PassFactory> factories_;
};
```

### 2. CustomPassPlugin 接口设计

MindSpore 插件系统核心接口：

```cpp
// 插件基类接口定义（简化版）
class CustomPassPlugin {
 public:
  virtual ~CustomPassPlugin() = default;

  // 插件基本信息
  virtual std::string GetPluginName() const = 0;

  // Pass 发现接口 - 核心集成点
  virtual std::vector<std::string> GetAvailablePassNames() const = 0;

  // Pass 创建接口 - 按需创建Pass实例
  virtual std::shared_ptr<Pass> CreatePass(const std::string &pass_name) const = 0;

  // 状态控制（默认启用）
  virtual bool IsEnabled() const { return true; }
};
```

#### 接口设计原则
- **发现机制**: 通过`GetAvailablePassNames()`发现可用Pass
- **按需创建**: 通过`CreatePass()`按名称创建Pass实例
- **简化生命周期**: 移除了Initialize/Cleanup，简化资源管理

### 3. REGISTER_PASS 宏设计

用于在 Pass 头文件中注册 Pass：

```cpp
// 简化版注册宏 (实际实现)
#define REGISTER_PASS(PassClass) \
  static bool PassClass##_registered = []() { \
    mindspore::opt::PassRegistry::Instance().RegisterPass( \
      []() -> std::shared_ptr<mindspore::opt::Pass> { \
        return std::make_shared<PassClass>(); \
      } \
    ); \
    return true; \
  }();
```

#### 设计原理
1. **编译时注册**: 通过静态变量初始化在编译时自动注册
2. **静态初始化**: 利用 C++ 静态初始化机制确保注册在程序启动时完成
3. **全局管理**: 所有注册信息集中存储在全局注册表中

### 4. MSCustomPassPlugin 实现设计

```cpp
// 插件实现类（基于自动注册机制）
class MSCustomPassPlugin : public CustomPassPlugin {
 public:
  // 插件信息
  std::string GetPluginName() const override {
    return "ms_custom_pass_plugin";
  }

  // Pass 发现（从注册表获取）
  std::vector<std::string> GetAvailablePassNames() const override {
    auto& registry = PassRegistry::Instance();
    auto pass_names = registry.GetAllPassNames();
    MS_LOG(INFO) << "GetAvailablePassNames called, found " << pass_names.size() << " passes";
    return pass_names;
  }

  // Pass 创建（按需从注册表创建）
  std::shared_ptr<Pass> CreatePass(const std::string& pass_name) const override {
    auto& registry = PassRegistry::Instance();
    auto factory = registry.GetPassFactory(pass_name);

    if (factory) {
      auto pass = factory();
      MS_LOG(INFO) << "Created pass '" << pass_name << "' successfully";
      return pass;
    } else {
      MS_LOG(WARNING) << "Pass '" << pass_name << "' not found in registry";
      return nullptr;
    }
  }
};
```

#### 导出接口设计
```cpp
// 使用标准插件宏自动生成导出函数
EXPORT_CUSTOM_PASS_PLUGIN(mindspore::opt::MSCustomPassPlugin)
```

## Pass 开发指南

### 1. Pass 注册实现

在 Pass 头文件的末尾添加注册宏：

```cpp
// 示例：在 add_rms_norm_fusion_pass.h 末尾添加
REGISTER_PASS(AddRmsNormFusionPass)
```

### 2. Pass 实现设计

#### Pass 头文件设计

```cpp
// my_custom_pass.h
#ifndef MINDSPORE_CUSTOM_PASS_MY_CUSTOM_PASS_H_
#define MINDSPORE_CUSTOM_PASS_MY_CUSTOM_PASS_H_

#include "include/backend/optimizer/pass.h"
#include "include/backend/optimizer/pattern_to_pattern.h"
#include "utils/log_adapter.h"
#include "pass_registry.h"

namespace mindspore {
namespace opt {

class MyCustomPass : public PatternToPatternPass {
public:
  MyCustomPass() : PatternToPatternPass("MyCustomPass") {}

  void DefineSrcPattern(SrcPattern* src_pattern) override;
  void DefineDstPattern(DstPattern* dst_pattern) override;
  bool CheckMatchedDAG(const PatternMap& pattern_map,
                       const FuncGraphPtr& func_graph,
                       const AnfNodePtr& node) const override;

private:
  static AnfNodePtr BuildOptimizedOp(const PatternMap& m, const AnfNodePtr& default_node);
};

} // namespace opt
} // namespace mindspore

// 自动注册宏
REGISTER_PASS(MyCustomPass)

#endif // MINDSPORE_CUSTOM_PASS_MY_CUSTOM_PASS_H_
```

#### Pass 逻辑实现设计

```cpp
// my_custom_pass.cc
#include "my_custom_pass.h"
#include "ir/primitive.h"

namespace mindspore {
namespace opt {

void MyCustomPass::DefineSrcPattern(SrcPattern* src_pattern) {
  // 定义源模式：匹配特定的操作序列
  (*src_pattern)
    .AddVar("input1")
    .AddVar("input2")
    .AddCNode("target_op", {prim::kPrimTargetOp, "input1", "input2"});
}

void MyCustomPass::DefineDstPattern(DstPattern* dst_pattern) {
  // 定义目标模式：替换为优化后的操作
  (*dst_pattern).AddCNode("optimized_op",
    {prim::kPrimOptimizedOp, "input1", "input2"},
    BuildOptimizedOp);
}

bool MyCustomPass::CheckMatchedDAG(const PatternMap& pattern_map,
                                   const FuncGraphPtr& func_graph,
                                   const AnfNodePtr& node) const {
  // 自定义验证逻辑：检查匹配条件
  // - 验证输入节点存在性
  // - 检查节点类型兼容性
  // - 验证形状和数据类型要求
  return true;
}

AnfNodePtr MyCustomPass::BuildOptimizedOp(const PatternMap& m, const AnfNodePtr& default_node) {
  // 构建优化后的节点
  auto input1 = m.Get("input1");
  auto input2 = m.Get("input2");

  if (!input1 || !input2) {
    return nullptr;
  }

  // 创建新的优化节点
  auto func_graph = default_node->func_graph();
  auto prim = prim::GetPrimitiveFromCNode(default_node);

  return func_graph->NewCNode({prim, input1, input2});
}

} // namespace opt
} // namespace mindspore
```

### 3. Pass 设计模式示例

#### ReplaceAddNFusionPass 设计

优化目标：将 `AddN(MakeTuple(A, B))` 替换为 `Add(A, B)`

```cpp
// 源模式定义
void ReplaceAddNFusionPass::DefineSrcPattern(SrcPattern* src_pattern) {
  (*src_pattern)
    .AddVar("A")
    .AddVar("B")
    .AddCNode("maketuple", {prim::kPrimMakeTuple, "A", "B"})
    .AddCNode("addn", {prim::kPrimAddN, "maketuple"});
}

// 目标模式定义
void ReplaceAddNFusionPass::DefineDstPattern(DstPattern* dst_pattern) {
  (*dst_pattern).AddCNode("add", {prim::kPrimAdd, "A", "B"}, BuildAdd);
}

// 验证逻辑设计
bool ReplaceAddNFusionPass::CheckMatchedDAG(const PatternMap& pattern_map,
                                            const FuncGraphPtr& func_graph,
                                            const AnfNodePtr& node) const {
  // 检查 AddN 节点有效性
  auto addn_node = pattern_map.Get("addn");
  if (!addn_node || !IsAddNNode(addn_node)) {
    return false;
  }

  // 检查输入数量约束
  if (GetAddNInputCount(addn_node) != 2) {
    return false;
  }

  // 跳过 UInt32 输出类型
  if (IsUInt32Output(addn_node)) {
    return false;
  }

  return true;
}
```

#### AddRmsNormFusionPass 设计

优化目标：将 `RmsNorm(Add(x1, x2), gamma, eps)` 融合为 `AddRmsNorm(x1, x2, gamma, eps)`

```cpp
// 源模式定义
void AddRmsNormFusionPass::DefineSrcPattern(SrcPattern* src_pattern) {
  (*src_pattern)
    .AddVar("x1")
    .AddVar("x2")
    .AddVar("gamma")
    .AddVar("eps")
    .AddCNode("add", {prim::kPrimAdd, "x1", "x2"})
    .AddCNode("rms_norm", {prim::kPrimRmsNorm, "add", "gamma", "eps"});
}

// 目标模式定义
void AddRmsNormFusionPass::DefineDstPattern(DstPattern* dst_pattern) {
  (*dst_pattern).AddCNode("add_rms_norm",
    {std::make_shared<Primitive>("AddRmsNorm"), "x1", "x2", "gamma", "eps"},
    BuildAddRmsNorm);
}

// 验证逻辑设计
bool AddRmsNormFusionPass::CheckMatchedDAG(const PatternMap& pattern_map,
                                           const FuncGraphPtr& func_graph,
                                           const AnfNodePtr& node) const {
  // 检查 RmsNorm 和 Add 节点有效性
  auto rms_norm_node = pattern_map.Get("rms_norm");
  auto add_node = pattern_map.Get("add");

  if (!rms_norm_node || !add_node) {
    return false;
  }

  // 验证输入类型兼容性
  if (!CheckInputTypesCompatible(rms_norm_node, add_node)) {
    return false;
  }

  // 验证 Add 输入形状兼容性
  if (!CheckAddInputShapesCompatible(add_node)) {
    return false;
  }

  return true;
}
```

### 4. 插件集成设计

插件通过简化的接口与MindSpore框架集成：

```cpp
// 插件接口实现示例
class MSCustomPassPlugin : public CustomPassPlugin {
public:
    // 1. 发现阶段：返回所有可用Pass
    std::vector<std::string> GetAvailablePassNames() const override {
        auto& registry = PassRegistry::Instance();
        return registry.GetAllPassNames();  // 从注册表获取所有Pass名称
    }

    // 2. 创建阶段：按需创建具体Pass实例
    std::shared_ptr<Pass> CreatePass(const std::string& pass_name) const override {
        auto& registry = PassRegistry::Instance();
        auto factory = registry.GetPassFactory(pass_name);

        if (factory) {
            return factory();  // 使用工厂函数创建Pass实例
        }
        return nullptr;
    }
};

// 框架调用流程
// 1. CustomPassPluginManager 加载插件
// 2. 调用 GetAvailablePassNames() 发现Pass
// 3. 遍历Pass列表，调用 CreatePass() 创建实例
// 4. 将创建的Pass直接添加到GraphOptimizer
```

#### Python 应用集成

MindSpore 提供了实验性的Python API用于注册自定义Pass：

```python
import mindspore.graph as graph
from mindspore import context

# 设置运行环境
context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

# 注册自定义 Pass 插件
success = graph.register_custom_pass(
    pass_name="AddRmsNormFusionPass",       # 期望的Pass名称
    plugin_so_path="/path/to/libpass.so",  # 插件动态库路径（绝对路径）
    device="ascend",                       # 目标设备
    stage=""                              # 预留字段，当前为空
)

print(f"Pass registration: {'success' if success else 'failed'}")

# 支持的设备类型：
# - "cpu": CPU设备
# - "gpu": GPU设备
# - "ascend": 昇腾NPU设备
# - "all": 所有设备（默认值）

# 多Pass注册示例
graph.register_custom_pass("ReplaceAddNFusionPass", "/path/to/libpass.so", "ascend")
graph.register_custom_pass("AddRmsNormFusionPass", "/path/to/libpass.so", "ascend")

# 构建和执行模型 - Pass会在图优化阶段自动应用
# model = create_model()
# model.train()  # Custom Pass会在编译阶段自动执行
```

#### API参数说明

- **pass_name**: Pass名称，必须与插件中实际提供的Pass名称匹配
- **plugin_so_path**: 插件动态库的绝对路径
- **device**: 目标设备类型，用于设备特定优化
- **stage**: 预留字段，用于未来的多阶段优化支持

#### 注意事项

⚠️ **实验性API**: `register_custom_pass` 是实验性API，可能在未来版本中发生变化
📁 **路径要求**: plugin_so_path 必须是绝对路径
🔄 **执行时机**: Pass会在图编译预处理阶段自动执行，无需手动触发

## 调试和监控设计

### 日志系统设计

启用详细日志来查看注册过程：

```bash
export GLOG_v=2  # 启用详细日志
```

日志输出会显示：
- Pass 注册过程
- 插件发现的 Pass 数量
- 每个 Pass 的添加过程
- 模式匹配过程
- 图变换过程

### 监控机制设计

#### Pass 执行时间监控设计

```cpp
class MonitoredPass : public PatternToPatternPass {
public:
    AnfNodePtr Run(const FuncGraphPtr& func_graph,
                   const AnfNodePtr& node) override {
        auto start = std::chrono::high_resolution_clock::now();

        auto result = PatternToPatternPass::Run(func_graph, node);

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

        MS_LOG(INFO) << "Pass " << name() << " took " << duration.count() << "ms";
        return result;
    }
};
```

#### 内存使用监控设计

```cpp
// 在关键节点添加内存使用日志
MS_LOG(INFO) << "Memory usage before optimization: " << GetCurrentMemoryUsage();
MS_LOG(INFO) << "Memory usage after optimization: " << GetCurrentMemoryUsage();
```

## 故障排除设计

### Pass 注册问题排查

**可能原因：**
1. `REGISTER_PASS` 宏没有正确添加
2. Pass 头文件没有被包含在编译中
3. 宏参数不正确
4. Pass 类名与宏中的类名不匹配

**解决方案：**
1. 检查 `REGISTER_PASS` 宏是否正确添加在头文件末尾
2. 确保 Pass 头文件被包含在 CMakeLists.txt 中
3. 查看日志确认注册过程
4. 检查编译错误信息

### Pass 构建问题排查

**可能原因：**
1. Pass 类定义有语法错误
2. 缺少必要的头文件包含
3. 命名空间不正确
4. 基类继承问题

**解决方案：**
1. 检查 Pass 类定义的语法
2. 确保包含了所有必要的头文件
3. 验证命名空间是否正确
4. 检查基类继承是否正确

### 插件加载问题排查

**可能原因：**
1. 动态库路径不正确
2. 动态库编译失败
3. ABI 不兼容
4. 缺少依赖库

**解决方案：**
1. 检查动态库文件是否存在
2. 验证动态库是否正确编译
3. 确保 ABI 设置与 MindSpore 一致
4. 检查是否缺少必要的依赖库

### 模式匹配问题排查

**可能原因：**
1. 模式定义不正确
2. 源模式过于严格或宽松
3. 目标模式构建函数有问题
4. 验证逻辑过于严格

**解决方案：**
1. 简化模式定义，从基本匹配开始
2. 添加详细的调试日志
3. 检查构建函数的实现
4. 调整验证逻辑条件

## 性能优化设计

### Pass 设计优化原则

#### 模式匹配优化策略
- **精确匹配**: 尽量使用具体的节点类型而不是通配符
- **条件预检查**: 在 `CheckMatchedDAG` 中加入快速失败条件
- **缓存结果**: 复用计算结果避免重复计算

#### 图变换优化策略
- **最小化变化**: 只修改必要的节点和连接
- **保持结构**: 尽量保持原图的结构特征
- **原子操作**: 确保图变换的原子性

### 编译优化设计

```cmake
# 启用编译优化
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")

# 启用链接时优化
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
```

## 开发规范设计

### Pass 开发规范

#### 命名规范设计
- Pass 类名以 `Pass` 结尾
- 使用描述性的名称，如 `ReplaceAddNFusionPass`
- 宏名使用全大写加下划线

#### 代码组织规范设计
- 每个 Pass 一个头文件和一个实现文件
- 相关函数分组组织
- 详细注释关键逻辑

### 测试策略设计

#### 单元测试设计
- 测试单个 Pass 的功能
- 覆盖各种输入情况
- 验证输出正确性

#### 集成测试设计
- 测试 Pass 在完整流程中的表现
- 验证与其他 Pass 的兼容性
- 性能和正确性双重验证
