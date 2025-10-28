# 测试代码重构说明 - 拆分复合表达式

## 📋 变更摘要

将 Ascend 测试用例中的复合表达式（多个算子写在一行）拆分为多条语句，让每个算子操作单独占一行，使用显式的中间变量。

## 🐛 问题原因

### 原始问题

当测试代码中将多个算子写在一行时（如 `h1 = torch.matmul(x, w1) + b1`），LLM 可能会混淆：

1. **语法层面**：这是一个复合表达式，matmul 和 add 在同一行
2. **语义层面**：这是两个独立的算子操作

### LLM 的困惑

```python
# 原始写法
h1 = torch.matmul(x, w1) + b1
```

**LLM 的推理**：
- "这行代码把 matmul 和 add 写在一起"
- "Prompt 说要'保持所有中间变量的定义'"
- "这里没有中间变量，是一个完整的表达式"
- "用户已经把它们写在一起了，我应该保持原样"
- "即使 matmul_epilogue 被禁用，但这是用户的原始写法"

**结果**：LLM 认为这是一个"原子操作"，而不是需要判断是否融合的"算子组合"。

### Prompt 约束冲突

在 `graph_plan_split.j2` 中有以下约束：

```
4. **保持语义不变**：
   - 不要改变代码的执行逻辑和计算结果
   - 保持所有中间变量的定义  ← 这里造成了歧义
```

当算子写在一行时，没有显式的中间变量，LLM 倾向于"保持原样"而不是"拆分判断"。

## ✅ 解决方案

### 重构原则

将复合表达式拆分为多条语句，每个算子操作使用显式的中间变量：

```python
# 修改前（复合表达式）
h1 = torch.matmul(x, w1) + b1

# 修改后（拆分为独立语句）
h1_mm = torch.matmul(x, w1)  # matmul 操作
h1 = h1_mm + b1               # add 操作
```

### 为什么这样有效？

1. **明确算子边界**：每个算子操作单独一行，边界清晰
2. **显式中间变量**：`h1_mm` 作为 matmul 的输出，LLM 可以识别这是一个独立的中间结果
3. **便于策略判断**：LLM 可以分别判断是否融合 matmul 和 add，而不是把它们当作一个整体
4. **符合 Prompt 约束**：保持了中间变量的定义，同时让 LLM 能够按策略进行融合判断

## 📝 修改详情

### Case 2: LayerNorm + Linear + GELU

**修改内容**：拆分 `x_norm * gamma + beta`

```python
# 修改前
x_scaled = x_norm * gamma + beta

# 修改后
x_scaled_tmp = x_norm * gamma
x_scaled = x_scaled_tmp + beta
```

**原因**：让 LLM 能识别这是两个独立的 elementwise 操作（mul 和 add）。

---

### Case 4: Residual + BatchNorm + ReLU

**修改内容**：拆分 `out_norm * gamma + beta`

```python
# 修改前
out_scaled = out_norm * gamma + beta

# 修改后
out_scaled_tmp = out_norm * gamma
out_scaled = out_scaled_tmp + beta
```

**原因**：同 Case 2，拆分 elementwise 操作。

---

### Case 8: Fused MLP + Back-to-Back Matmul 🔑

**修改内容**：拆分所有 `matmul + add` 组合

```python
# 修改前
h1 = torch.matmul(x, w1) + b1
h1_act = torch.relu(h1)
h2 = torch.matmul(h1_act, w2) + b2
...
result2 = torch.relu(y + b1[:512])

# 修改后
h1_mm = torch.matmul(x, w1)
h1 = h1_mm + b1
h1_act = torch.relu(h1)
h2_mm = torch.matmul(h1_act, w2)
h2 = h2_mm + b2
...
y_bias = y + b1[:512]
result2 = torch.relu(y_bias)
```

**原因**：
- **这是关键修改**！拆分 `matmul + add`，防止 LLM 误认为是 matmul epilogue
- 当 `matmul_epilogue` 被禁用时，LLM 应该识别出这是两个独立操作，不应融合
- 拆开写后，LLM 能看到 `h1_mm` 和 `h1` 是两个独立的中间变量

---

### Case 11: Loop Fusion (LayerNorm + Reduction)

**修改内容**：拆分 LayerNorm 的复合表达式

```python
# 修改前
y1 = (x1 - mean1) / torch.sqrt(var1 + 1e-5) * gamma + beta

# 修改后
norm1 = (x1 - mean1) / torch.sqrt(var1 + 1e-5)
scaled1 = norm1 * gamma
y1 = scaled1 + beta
```

**原因**：
- LayerNorm 的公式太长，LLM 难以识别其中的独立算子
- 拆分后，每个步骤都有明确的中间变量
- 方便 LLM 识别 elementwise 融合机会

对 `y2` 和 `y3` 也做了同样的拆分。

---

### CUDA 和 CPU 测试代码

**状态**：✅ 无需修改

```python
# CUDA 和 CPU 的测试代码已经是拆开的写法
def forward(self, x, weight, bias):
    t1 = x * 2.0
    t2 = t1 + bias
    t3 = torch.sigmoid(t2)
    t4 = torch.matmul(t3, weight)  # matmul 单独一行
    t5 = torch.relu(t4)            # relu 单独一行
    t6 = t5 + bias
    output = torch.sum(t6, dim=-1)
    return output
```

每个算子操作已经单独占一行，符合重构原则。

## 🎯 预期效果

### 修改前的行为

```python
# 测试代码
h1 = torch.matmul(x, w1) + b1

# 配置：禁用 matmul_epilogue
enabled_strategies: [
  "elemwise_fusion",
  # "matmul_epilogue",  # 禁用
  ...
]

# LLM 的输出（错误）
# PART[1]: LLM_HINT_START
# kernel_name: aikg_fused_part_1
h1 = torch.matmul(x, w1) + b1  # ❌ 仍然融合了 matmul + add
# PART[1]: LLM_HINT_END
```

### 修改后的行为

```python
# 测试代码（重构后）
h1_mm = torch.matmul(x, w1)
h1 = h1_mm + b1

# 配置：禁用 matmul_epilogue
enabled_strategies: [
  "elemwise_fusion",
  # "matmul_epilogue",  # 禁用
  ...
]

# LLM 的输出（正确）
# PART[1]: LLM_HINT_START
# kernel_name: aikg_fused_part_1
h1_mm = torch.matmul(x, w1)  # matmul 单独
# PART[1]: LLM_HINT_END

# PART[2]: LLM_HINT_START
# kernel_name: aikg_fused_part_2
h1 = h1_mm + b1  # add 单独（或与其他 elementwise 融合）
# PART[2]: LLM_HINT_END
```

**关键**：LLM 不再把 matmul + add 看作一个整体，而是两个独立的操作。

## 📊 修改统计

| Case | 修改内容 | 行数变化 | 关键性 |
|------|---------|---------|--------|
| Case 2 | 拆分 `x_norm * gamma + beta` | +1 行 | 中等 |
| Case 4 | 拆分 `out_norm * gamma + beta` | +1 行 | 中等 |
| Case 8 | 拆分 `matmul + add` (3处) | +3 行 | **高** |
| Case 11 | 拆分 LayerNorm 表达式 (3处) | +6 行 | 中等 |
| **总计** | | **+11 行** | |

## 💡 最佳实践建议

### 编写测试代码时

1. **每个算子单独一行**
   ```python
   # 好的写法
   y = torch.matmul(x, w)
   z = y + b
   
   # 避免的写法
   z = torch.matmul(x, w) + b
   ```

2. **使用有意义的中间变量名**
   ```python
   # 好的写法
   h1_mm = torch.matmul(x, w1)
   h1 = h1_mm + b1
   
   # 不太好但可接受
   tmp1 = torch.matmul(x, w1)
   tmp2 = tmp1 + b1
   ```

3. **复杂表达式逐步分解**
   ```python
   # 避免
   y = (x - mean) / torch.sqrt(var + 1e-5) * gamma + beta
   
   # 推荐
   norm = (x - mean) / torch.sqrt(var + 1e-5)
   scaled = norm * gamma
   y = scaled + beta
   ```

### 为什么这样写？

1. **帮助 LLM 理解**：明确的算子边界让 LLM 更容易识别融合机会
2. **便于调试**：每个中间结果都有变量名，方便打印和检查
3. **提高可读性**：代码结构更清晰，一眼就能看出算子依赖关系
4. **符合编译器习惯**：大多数编译器和优化器也是按语句（statement）而不是表达式（expression）进行分析

## 🔗 相关问题

### Q1: 这样写会影响性能吗？

**A**: 不会。这只是测试代码的写法，实际执行时：
- PyTorch 会将这些操作编译为计算图
- 中间变量不会额外分配内存（lazy evaluation）
- GraphPlan 会根据策略决定如何融合，与原始写法无关

### Q2: 为什么不修改 Prompt 而是修改代码？

**A**: 两个原因：
1. **清晰性**：拆开写本身就更清晰，符合最佳实践
2. **鲁棒性**：依赖 LLM 理解"语法上一行 ≠ 语义上融合"太脆弱，容易出错

### Q3: 是否需要将所有复合表达式都拆开？

**A**: 取决于情况：
- **算子组合**（如 matmul + add）：应该拆开
- **数学公式**（如 GELU 激活函数）：可以保持原样
- **简单 elementwise**（如 x * 2.0 + 1.0）：可选，但拆开更好

## 📚 相关文档

- `BUGFIX_PROMPT_HARDCODED.md` - Prompt 硬编码问题修复
- `EPILOGUE_FUSION_REMOVAL.md` - epilogue_fusion 策略移除
- `STRATEGY_CONTROL.md` - 策略控制指南
- `test_graph_plan.py` - 测试代码（已修改）

