## GraphPlan 实验性子功能

### 概述
- **GraphPlan** 是 AIKG 的实验性“子图规划优化”组件：加载架构专属策略文档，调用 LLM 分析框架侧代码（PyTorch/MindSpore/NumPy），在不改变语义的前提下为目标硬件（CPU/CUDA/Ascend）生成带 `LLM_HINT` 的优化建议，并通过验证器闭环校验。
- **输入**：原始 framework 代码与任务描述（含后端、架构、DSL 等）。
- **输出**：插入 `LLM_HINT` 的优化建议代码 + 轻量 DSL 包装函数；以及验证结果。

### 支持范围
- **CPU**: 框架 `torch`，DSL `cpp`
- **CUDA (A100/V100)**: 框架 `torch`，DSL `triton` / `cuda_c` / `tilelang_cuda`
- **Ascend (910B4/310P3)**: 框架 `torch`/`mindspore`/`numpy`，DSL `triton` / `swft` / `tilelang_npuir`

### 目录结构（节选）
```
experimental/graph_plan/
├── graph_plan_agent.py
├── graph_plan_task.py
├── graph_plan_workflow.yaml
├── graph_plan_config.yaml
├── graph_plan_config_{cuda|ascend}.yaml
├── USAGE.md
├── OPTIMIZATION_EXAMPLE.md
└── strategies/{arch}/*.md
```

### 工作流程
```
[输入: 原始代码 + 任务描述 + 后端/架构/DSL]
            |
            v
   加载配置与工作流 (YAML)
            |
            v
     GraphPlanAgent
   - 读取策略文档
   - 构造提示词并调用 LLM
   - 产出带 LLM_HINT 的代码 + DSL 包装
            |
            v
     KernelVerifier
   - 注入/替换待测代码
   - 分配设备运行
   - 正确性验证/日志
            |
            v
          finish
  [输出: 验证结果 + 优化建议代码]
```

### 关键组件
- **GraphPlanAgent** (`graph_plan_agent.py`)
  - 加载 `strategies/{arch}/*.md` 作为优化知识；调用真实 LLM 生成“带 LLM_HINT 的代码”。
  - 生成一个实际复用 `Model` 的 DSL 包装函数（不改变语义）。
- **GraphPlanTask** (`graph_plan_task.py`)
  - 工作流驱动 `graph_plan → verifier → finish`，并在 verifier 前注入 `graph_plan` 生成代码。
- **工作流/配置**
  - `graph_plan_workflow.yaml`: 起始 agent、可达后继、输出字段。
  - `graph_plan_config*.yaml`: LLM 模型、策略目录、验证超时、工作流路径等。
- **策略系统**
  - 策略文档按架构组织（如 `strategies/ascend910b4/*.md`），运行时自动加载并注入 LLM 提示词。

### 快速开始
```bash
cd aikg
source env.sh

# CPU 测试（或省略 --backend，默认为 CPU）
python python/ai_kernel_generator/experimental/graph_plan/test_graph_plan.py --backend cpu

# CUDA A100 测试
python python/ai_kernel_generator/experimental/graph_plan/test_graph_plan.py --backend cuda

# Ascend 910B4 测试
python python/ai_kernel_generator/experimental/graph_plan/test_graph_plan.py --backend ascend
```
- 测试依赖可用的 LLM 服务与对应硬件环境（CUDA/Ascend）。

### 配置说明（统一结构）
```yaml
agent_model_config:
  graph_plan: <model_name>
  conductor: <model_name>
workflow_config_path: "python/ai_kernel_generator/experimental/graph_plan/graph_plan_workflow.yaml"
docs_dir:
  graphplanagent: "experimental/graph_plan/strategies"
```

### 示例（精简版）
原始（PyTorch）：
```python
import torch

class Model(torch.nn.Module):
    def forward(self, x, weight, bias):
        t1 = x * 2.0
        t2 = t1 + bias
        t3 = torch.sigmoid(t2)
        t4 = torch.sum(t3, dim=-1, keepdim=True)
        t5 = torch.matmul(x, weight)
        t6 = torch.relu(t5)
        out = torch.mean(t6, dim=-1)
        return out
```

GraphPlan 标注后（仅插入优化提示，不改语义）：
```python
import torch

class Model(torch.nn.Module):
    def forward(self, x, weight, bias):
        # LLM_HINT_START
        # 融合 elementwise (mul+add+sigmoid) + reduce_sum
        # 建议寄存器内完成 Ewise，使用 block-level reduction
        t1 = x * 2.0
        t2 = t1 + bias
        t3 = torch.sigmoid(t2)
        t4 = torch.sum(t3, dim=-1, keepdim=True)
        # LLM_HINT_END

        # LLM_HINT_START
        # matmul + ReLU epilogue 融合（在累加器寄存器直接激活）
        t5 = torch.matmul(x, weight)
        t6 = torch.relu(t5)
        # LLM_HINT_END

        # LLM_HINT_START
        # reduce_mean 建议优先使用库算子
        out = torch.mean(t6, dim=-1)
        # LLM_HINT_END
        return out
```
- 更完整说明见 `OPTIMIZATION_EXAMPLE.md`（包含 Triton 思路示例，本文省略具体内核实现）。

### 扩展支持
- **添加新架构**：创建 `strategies/{new_arch}/` 并添加对应 `.md` 策略文档。
- **添加新策略**：在架构目录下新增 `.md`（如 `matmul_epilogue.md`、`reduce_optimization.md`、`memory_layout.md`）。
- **注册检查**：确保新架构在全局配置中可被识别与加载。

### 关键注意点
- `LLM_HINT` 仅标注优化机会，不应改变原始语义与可观测行为。
- 策略文档是提示词的重要组成部分，请按架构维护并持续迭代。
- 统一工作流与验证闭环，确保每次建议都能被实际运行校验。
