# GraphPlan 使用说明

## 概述

GraphPlan 是 AIKG 的实验性子图规划优化组件，利用 LLM 分析深度学习框架代码并生成针对特定硬件后端的优化建议。

## 支持的硬件配置

### CPU 后端
- **架构**: x86_64, aarch64
- **框架**: torch
- **DSL**: cpp

### Ascend 后端
- **Ascend910B4**
  - 框架: torch, mindspore
  - DSL: triton, triton-russia, tilelang_npuir
  
- **Ascend310P3**
  - 框架: torch, mindspore, numpy
  - DSL: swft

### CUDA 后端
- **A100/V100**
  - 框架: torch
  - DSL: triton, cuda_c, tilelang_cuda

## 快速开始

### 1. CPU 后端测试（Mock 模式）

```bash
cd /Users/qiaolina/yiyanzhi/code/akg/aikg/python/ai_kernel_generator/experimental/graph_plan

# 运行 CPU 测试（默认）
python test_graph_plan.py

# 或明确指定 CPU 后端
python test_graph_plan.py --backend cpu
```

### 2. Ascend 后端测试（真实 LLM 模式）

```bash
cd /Users/qiaolina/yiyanzhi/code/akg/aikg/python/ai_kernel_generator/experimental/graph_plan

# 运行 Ascend910B4 测试（使用真实 LLM）
python test_graph_plan.py --backend ascend
```

**注意**: 
- CPU 测试使用 Mock 模式（跳过真实 LLM 调用），适合快速验证流程
- Ascend 测试使用真实 LLM 进行代码分析和优化建议生成
- Ascend 测试需要：
  - LLM API 可访问（如 vllm_deepseek_r1_default）
  - 在具有 Ascend NPU 的环境中运行（用于 verifier）

## 配置文件说明

### graph_plan_config.yaml
主配置文件，包含：
- LLM 模型配置
- 工作流路径
- 验证超时设置
- 策略文档路径

### graph_plan_config_cpu_mock.yaml
CPU Mock 测试配置，启用 `use_mock_llm: true`

### graph_plan_config_ascend.yaml
Ascend 测试配置，针对 Ascend910B4 架构，使用真实 LLM

### graph_plan_workflow.yaml
工作流定义：
```
graph_plan → verifier → finish
```

## 策略系统

策略文档按架构组织：
```
strategies/
├── cpu/
│   └── elemwise_fusion.md
├── ascend910b4/
│   └── elemwise_fusion.md
└── {其他架构}/
    └── {策略文档}.md
```

添加新策略：
1. 在对应架构目录下创建 `.md` 文件
2. 策略会在运行时自动加载

## 工作流程

1. **输入**: 框架代码（PyTorch/MindSpore/NumPy）
2. **GraphPlanAgent**: 
   - 加载架构对应的策略文档
   - 通过 LLM 分析代码
   - 生成带 `LLM_HINT` 注释的优化建议
3. **KernelVerifier**: 验证生成代码的正确性
4. **输出**: 验证结果和优化建议代码

## 示例：生成的代码格式

```python
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, a, b, c):
        # LLM_HINT_START
        """
        优化建议：elementwise 融合
        下面的操作可融合为单个 kernel
        - 加法: x = a + b
        - 乘法: y = x * c
        - ReLU: z = relu(y)
        """
        x = a + b  # shape: [N, M], dtype: float32
        y = x * c  # shape: [N, M], dtype: float32
        z = torch.relu(y)  # shape: [N, M], dtype: float32
        # LLM_HINT_END
        return z

def get_init_inputs():
    return []

def get_inputs():
    a = torch.randn(1024, 512)
    b = torch.randn(1024, 512)
    c = torch.randn(1024, 512)
    return [a, b, c]
```

## LLM 模式说明

### CPU 测试 - Mock 模式
- 配置: `graph_plan_config_cpu_mock.yaml`
- `use_mock_llm: true`
- 跳过真实 LLM 调用，返回预定义代码
- 适合快速验证流程

### Ascend 测试 - 真实 LLM 模式
- 配置: `graph_plan_config_ascend.yaml`
- `use_mock_llm: false`
- 调用真实 LLM API 进行代码分析
- 需要确保 LLM 服务可访问（如 vllm_deepseek_r1_default）

## 扩展支持

### 添加新架构

1. 创建策略目录：
```bash
mkdir -p strategies/{new_arch}/
```

2. 添加策略文档：
```bash
# 创建 strategies/{new_arch}/elemwise_fusion.md
# 定义该架构的优化策略
```

3. 确保架构在 `VALID_CONFIGS` 中注册（参考 `core/utils.py`）

### 添加新策略

在对应架构目录下创建新的 `.md` 文件，例如：
- `matmul_fusion.md`
- `reduce_optimization.md`
- `memory_layout.md`

## 常见问题

### Q: Mock 模式和真实模式有什么区别？
A: 
- **Mock 模式** (CPU 测试): 跳过 LLM 调用，返回预定义的代码，用于快速验证流程
- **真实模式** (Ascend 测试): 调用 LLM API 进行实际的代码分析和优化建议生成

### Q: 为什么 CPU 用 Mock，Ascend 用真实 LLM？
A: CPU 测试主要用于验证流程逻辑，Mock 模式更快更稳定。Ascend 测试面向实际应用场景，使用真实 LLM 可以获得更准确的优化建议。

### Q: 如何验证 Ascend 后端？
A: 需要在具有 Ascend NPU 的机器上运行，并安装 `torch_npu` 或 `mindspore` 等框架。同时需要确保 LLM 服务可访问。

### Q: 策略文档的作用？
A: 策略文档会被注入到 LLM 的提示词中，指导 LLM 如何分析代码和生成优化建议。

## 开发者注意事项

- 保持语义不变：优化建议不应改变代码的执行逻辑
- 生成完整代码：必须包含 `Model` 类、`get_init_inputs`、`get_inputs` 等必要函数
- 遵循架构特性：针对不同架构（CPU/Ascend/CUDA）提供合适的优化建议

