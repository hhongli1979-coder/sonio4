# GraphPlan 策略控制指南

## 概述

GraphPlan 支持通过配置文件灵活控制启用哪些优化策略。你可以选择性地禁用某些策略（如 matmul 融合），只保留需要的优化手段。

---

## 🎯 如何禁用策略

### 方法 1: 修改配置文件

在你的配置文件（如 `graph_plan_config_ascend.yaml`）中，找到 `graph_plan.enabled_strategies` 字段：

```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion",           # ✅ 保留
    "reduction_fusion",          # ✅ 保留
    # "matmul_epilogue",         # ❌ 注释掉，禁用 matmul 融合
    # "epilogue_fusion",         # ❌ 禁用 epilogue 融合
    "horizontal_batch_fusion",   # ✅ 保留
    "permute_optimization",      # ✅ 保留
    "loop_fusion"                # ✅ 保留
  ]
```

### 方法 2: 创建自定义配置

复制现有配置文件，创建你自己的版本：

```bash
cp graph_plan_config_ascend.yaml my_config.yaml
# 编辑 my_config.yaml，修改 enabled_strategies
```

然后在测试或使用时指定自定义配置：

```python
config = load_config(config_path='path/to/my_config.yaml')
```

---

## 📋 可用策略列表

### Ascend910B4 支持的策略

| 策略名称 | 说明 | 适用场景 |
|---------|------|---------|
| `elemwise_fusion` | 逐元素操作融合 | mul, add, relu, sigmoid 等连续操作 |
| `reduction_fusion` | 规约操作融合 | sum, mean, max 等规约前后的操作 |
| ~~`epilogue_fusion`~~ | ~~模板算子 epilogue 融合~~ | **已废弃：与 matmul_epilogue 重叠** |
| `matmul_epilogue` | Matmul 专用 epilogue | matmul 后的逐元素操作 |
| `horizontal_batch_fusion` | 水平/批量融合 | 共享输入的独立操作、Cat 融合 |
| `permute_optimization` | Permute 优化 | 消除或融合 permute/transpose |
| `loop_fusion` | 循环层级融合 | 多个独立的 norm/reduction 操作 |

**注意**：`epilogue_fusion` 已从配置中移除，因为其功能与 `matmul_epilogue` 高度重叠。如果需要 matmul 融合，请使用 `matmul_epilogue`；如果不需要 matmul 融合，两者都不要启用。

### CUDA A100 支持的策略

| 策略名称 | 说明 | 备注 |
|---------|------|------|
| `elemwise_fusion` | 逐元素操作融合 | |
| ~~`epilogue_fusion`~~ | ~~通用 Epilogue 融合~~ | **已废弃：与专用策略重叠** |
| `matmul_epilogue` | Matmul epilogue | matmul 后融合专用 |
| `conv_extended_epilogue` | 卷积扩展 epilogue | conv 后融合专用 |
| `horizontal_batch_fusion` | 水平/批量融合 | |
| `permute_optimization` | Permute 优化 | |
| `reduction_fusion` | 规约融合 | |
| `loop_fusion` | 循环融合 | |

**注意**：`epilogue_fusion` 已从配置中移除。请使用专用策略：
- Matmul 融合 → `matmul_epilogue`
- Conv 融合 → `conv_extended_epilogue`

### CPU 支持的策略

| 策略名称 | 说明 |
|---------|------|
| `elemwise_fusion` | 逐元素操作融合 |

**注意**: CPU 目前只支持基础的 elementwise 融合策略。更多策略正在开发中。

---

## 💡 使用示例

### 示例 1: 只启用基础优化

如果你只想测试最基础的 elementwise 融合：

```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion"
  ]
```

### 示例 2: 禁用所有 matmul 相关优化

如果你不想让 LLM 考虑任何 matmul 融合：

```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion",
    "reduction_fusion",
    "horizontal_batch_fusion",
    "permute_optimization",
    "loop_fusion"
    # 注意：不包含 matmul_epilogue
    # epilogue_fusion 已废弃，不再使用
  ]
```

### 示例 3: 只启用常用融合

保留最常见的 3 种融合策略：

```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion",
    "reduction_fusion",
    "matmul_epilogue"  # 使用专用的 matmul 融合策略
  ]
```

### 示例 4: 加载所有策略（默认行为）

如果不指定 `enabled_strategies` 字段，或者注释掉整个 `graph_plan` 配置节，系统会加载该架构下的**所有**策略：

```yaml
# graph_plan:
#   enabled_strategies: [...]  # 注释掉或删除
```

---

## 🔍 运行时验证

修改配置后，运行测试时会在日志中看到策略加载信息：

```bash
python test_graph_plan.py --backend ascend
```

日志输出示例：

```
✅ 加载策略: elemwise_fusion
✅ 加载策略: reduction_fusion
跳过策略 matmul_epilogue（未在 enabled_strategies 中）
跳过策略 epilogue_fusion（未在 enabled_strategies 中）
✅ 加载策略: horizontal_batch_fusion
策略加载完成：启用 3/5 个策略
```

---

## 📝 注意事项

1. **策略名称必须精确匹配** Markdown 文件名（不含 `.md` 扩展名）
   - 正确：`"matmul_epilogue"`
   - 错误：`"matmul_epilogue.md"` 或 `"MatmulEpilogue"`

2. **禁用策略后，LLM 不会收到对应的优化文档**
   - LLM 的 prompt 中不会包含被禁用策略的内容
   - 生成的代码不会包含相关的优化建议

3. **测试用例兼容性**
   - 某些测试用例可能依赖特定策略
   - 禁用策略后，相关测试可能无法生成预期的优化建议

4. **性能影响**
   - 禁用策略会减少 LLM 需要处理的信息量
   - 可能加快 LLM 响应速度，但会降低优化机会

---

## 🚀 快速开始

1. **复制配置模板**：
   ```bash
   cp graph_plan_config_ascend.yaml my_config.yaml
   ```

2. **编辑策略列表**：
   ```yaml
   graph_plan:
     enabled_strategies: ["elemwise_fusion", "reduction_fusion"]
   ```

3. **使用自定义配置运行**：
   ```python
   from ai_kernel_generator.config.config_validator import load_config
   
   config = load_config(config_path='./my_config.yaml')
   task = GraphPlanTask(
       op_name='my_op',
       task_desc=task_desc,
       backend='ascend',
       arch='ascend910b4',
       config=config,  # 使用自定义配置
       ...
   )
   ```

---

## 📚 相关文档

- `strategies/ascend910b4/*.md` - Ascend 策略文档
- `strategies/a100/*.md` - CUDA A100 策略文档
- `strategies/cpu/*.md` - CPU 策略文档
- `TEST_CASES.md` - 测试用例与策略覆盖关系

