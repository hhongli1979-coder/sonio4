# epilogue_fusion 策略移除说明

## 📋 变更摘要

从 Ascend 和 CUDA 配置中移除了 `epilogue_fusion` 策略，因为其功能与专用策略重叠，导致混淆和冲突。

## 🐛 问题背景

### 策略重叠

项目中存在两个功能重叠的策略：

1. **`epilogue_fusion.md`** - 通用 Epilogue 融合策略
   - 适用于多种模板算子：matmul、conv 等
   - 第13行明确列出 `matmul/bmm` 作为模板算子类型
   - 第25-31行包含 matmul + bias/activation 等示例
   - 第64行注释：`matmul 后的 bias 与 relu 可融合为 matmul epilogue`

2. **`matmul_epilogue.md`** - Matmul 专用 Epilogue 融合策略
   - 专门针对 matmul/bmm 的 epilogue 融合
   - 与 `epilogue_fusion.md` 中的 matmul 部分内容完全重叠

### 导致的问题

当用户在配置中禁用 `matmul_epilogue` 时：

```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion",
    "reduction_fusion",
    "epilogue_fusion",        # ← 启用了！
    # "matmul_epilogue",      # ← 禁用了
    ...
  ]
```

**问题**：LLM 仍然会生成 matmul 融合建议，因为 `epilogue_fusion.md` 中包含大量 matmul 示例！

用户以为禁用了 matmul 融合，但实际上只是换了个策略名称而已。

## ✅ 解决方案

### 设计原则

**专用策略优先** - 对于特定类型的融合（如 matmul、conv），使用专用策略而不是通用策略：

- **Matmul 融合** → 使用 `matmul_epilogue`
- **Conv 融合** → 使用 `conv_extended_epilogue`（仅 CUDA）
- **通用 Epilogue** → 废弃 `epilogue_fusion`

### 具体修改

#### 1. Ascend910B4 配置

**修改前** (`graph_plan_config_ascend.yaml`):
```yaml
enabled_strategies: [
  "elemwise_fusion",
  "reduction_fusion",
  "epilogue_fusion",      # 包含 matmul 示例
  # "matmul_epilogue",    # 禁用但无效
  ...
]
```

**修改后**:
```yaml
enabled_strategies: [
  "elemwise_fusion",
  "reduction_fusion",
  # "epilogue_fusion",    # 已移除：与 matmul_epilogue 重叠
  # "matmul_epilogue",    # 禁用：不需要 matmul 融合
  ...
]
```

#### 2. CUDA A100 配置

**修改前** (`graph_plan_config_cuda.yaml`):
```yaml
enabled_strategies: [
  "elemwise_fusion",
  "reduction_fusion",
  "epilogue_fusion",       # 重叠！
  "matmul_epilogue",       # 重叠！
  "conv_extended_epilogue",
  ...
]
```

**修改后**:
```yaml
enabled_strategies: [
  "elemwise_fusion",
  "reduction_fusion",
  # "epilogue_fusion",       # 已移除：与专用策略重叠
  "matmul_epilogue",         # 保留：处理 matmul 融合
  "conv_extended_epilogue",  # 保留：处理 conv 融合
  ...
]
```

## 📝 迁移指南

### 如果你之前依赖 `epilogue_fusion`

#### 场景 1: 需要 Matmul 融合

**修改前**:
```yaml
enabled_strategies: ["epilogue_fusion"]
```

**修改后**:
```yaml
enabled_strategies: ["matmul_epilogue"]
```

#### 场景 2: 需要 Conv 融合（CUDA only）

**修改前**:
```yaml
enabled_strategies: ["epilogue_fusion"]
```

**修改后**:
```yaml
enabled_strategies: ["conv_extended_epilogue"]
```

#### 场景 3: 同时需要 Matmul 和 Conv 融合

**修改前**:
```yaml
enabled_strategies: ["epilogue_fusion"]
```

**修改后**:
```yaml
enabled_strategies: ["matmul_epilogue", "conv_extended_epilogue"]
```

#### 场景 4: 不需要任何模板算子融合

**修改前**:
```yaml
enabled_strategies: [
  "elemwise_fusion",
  # "epilogue_fusion"  # 禁用
]
```

**修改后**:
```yaml
enabled_strategies: [
  "elemwise_fusion"
  # 不包含 matmul_epilogue、conv_extended_epilogue
]
```

## 📂 策略文件保留

虽然从配置中移除了 `epilogue_fusion`，但策略文件本身仍然保留在目录中：

- `strategies/ascend910b4/epilogue_fusion.md`
- `strategies/a100/epilogue_fusion.md`

**原因**：
1. 保持向后兼容性（如果有自定义配置使用它）
2. 作为历史参考文档
3. 避免破坏现有代码

**效果**：只要配置文件中不列出，LLM 就不会收到该策略文档。

## 🎯 预期效果

### 禁用 Matmul 融合的正确方式

**配置** (`graph_plan_config_ascend.yaml`):
```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion",
    "reduction_fusion",
    # "matmul_epilogue",     # 禁用
    # "epilogue_fusion",     # 已移除（避免冲突）
    "horizontal_batch_fusion",
    "permute_optimization",
    "loop_fusion"
  ]
```

**测试代码**:
```python
def forward(self, x, weight, bias):
    t1 = x * 2.0           # ✅ 会融合（elemwise）
    t2 = t1 + bias         # ✅ 会融合（elemwise）
    t3 = torch.sigmoid(t2) # ✅ 会融合（elemwise）
    t4 = torch.matmul(t3, weight)  # ❌ 不会融合
    t5 = torch.relu(t4)            # ❌ 不会融合
    return t5
```

**验证**：
- ✅ elementwise 操作（t1, t2, t3）会被识别为可融合
- ❌ matmul + relu（t4, t5）**不会**被识别为可融合
- ✅ LLM 不会建议 matmul epilogue 融合

## 📚 相关文档

- `STRATEGY_CONTROL.md` - 策略控制完整指南（已更新）
- `DISABLE_STRATEGY_EXAMPLE.md` - 禁用策略示例（已更新）
- `BUGFIX_PROMPT_HARDCODED.md` - 相关的 prompt 硬编码问题修复

## ⚠️ 注意事项

1. **不影响现有测试** - 测试代码不需要修改，只是策略配置变化
2. **不影响策略文件** - `.md` 策略文档文件本身未被删除
3. **需要更新自定义配置** - 如果你有自定义配置文件，请按照上述迁移指南更新

## 🔄 相关修改

本次变更涉及以下文件：

1. ✅ `graph_plan_config_ascend.yaml` - 移除 epilogue_fusion
2. ✅ `graph_plan_config_cuda.yaml` - 移除 epilogue_fusion
3. ✅ `STRATEGY_CONTROL.md` - 标记 epilogue_fusion 为废弃
4. ✅ `DISABLE_STRATEGY_EXAMPLE.md` - 更新示例
5. ✅ `EPILOGUE_FUSION_REMOVAL.md` - 本文档（新建）

