## {{enable_flag}} 全 Elementwise 融合策略 (all_elem_fusion)

file_name: elemwise_fusion.md

rule_num: 001

strategy_name: all_elem_fusion

description:
将 shape 能匹配上的 elementwise (/with broadcast) 的 op 全部融合成一个 kernel。

---

### all_elem_fusion 策略示例

#### all_elem_fusion 示例 1：基础 elementwise 链
```python
# 融合前
x1 = input * 2.0
x2 = x1 + bias
output = torch.relu(x2)
```

```python
# 融合后
# PART[1]: LLM_HINT_START
# kernel_name: aikg_fused_part_1
# 融合策略: FROM all_elem_fusion (rule_num: 001)
x1 = input * 2.0  # x1.shape=(1024, 512), x1.dtype=float32
x2 = x1 + bias  # x2.shape=(1024, 512), x2.dtype=float32
output = torch.relu(x2)  # output.shape=(1024, 512), output.dtype=float32
# PART[1]: LLM_HINT_END
```

#### all_elem_fusion 示例 2：带广播的 elementwise
```python
# 融合前
x_scaled = x * scale
x_biased = x_scaled + bias
output = torch.tanh(x_biased)
```

```python
# 融合后
# PART[1]: LLM_HINT_START
# kernel_name: aikg_fused_part_1
# 融合策略: FROM all_elem_fusion (rule_num: 001)
x_scaled = x * scale  # x_scaled.shape=(256, 1024), x_scaled.dtype=float32
x_biased = x_scaled + bias  # x_biased.shape=(256, 1024), x_biased.dtype=float32
output = torch.tanh(x_biased)  # output.shape=(256, 1024), output.dtype=float32
# PART[1]: LLM_HINT_END
```

#### all_elem_fusion 反例 1：包含 matmul（不适用本策略）
```python
# 错误：不应该用 all_elem_fusion 融合
h = torch.matmul(x, weight)  # matmul 不是 elementwise
output = h + bias
```

#### all_elem_fusion 反例 2：包含 reduction（不适用本策略）
```python
# 错误：不应该用 all_elem_fusion 融合
x_scaled = x * 2.0
output = torch.sum(x_scaled, dim=-1)  # sum 是 reduction，不是 elementwise
```
