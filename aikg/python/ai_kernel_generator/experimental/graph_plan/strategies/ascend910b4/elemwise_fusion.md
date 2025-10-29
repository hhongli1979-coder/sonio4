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
# include_op_types: [elem, elem, elem]
x1 = input * 2.0  # op_type_list: [elem]; x1.shape=(1024, 512), x1.dtype=float32
x2 = x1 + bias  # op_type_list: [elem]; x2.shape=(1024, 512), x2.dtype=float32
output = torch.relu(x2)  # op_type_list: [elem]; output.shape=(1024, 512), output.dtype=float32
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
# include_op_types: [elem, elem, elem]
x_scaled = x * scale  # op_type_list: [elem]; x_scaled.shape=(256, 1024), x_scaled.dtype=float32
x_biased = x_scaled + bias  # op_type_list: [elem]; x_biased.shape=(256, 1024), x_biased.dtype=float32
output = torch.tanh(x_biased)  # op_type_list: [elem]; output.shape=(256, 1024), output.dtype=float32
# PART[1]: LLM_HINT_END
```

#### all_elem_fusion 示例 3：一行多算子，提取 elementwise 部分融合
```python
# 融合前
output = torch.mm(x, w) + bias1 + bias2 + bias3
```

```python
# 融合后
mm_result = torch.mm(x, w)  # op_type_list: [matmul]; mm_result.shape=(256, 512), mm_result.dtype=float32
# PART[1]: LLM_HINT_START
# kernel_name: aikg_fused_part_1
# 融合策略: FROM all_elem_fusion (rule_num: 001)
# include_op_types: [elem, elem, elem]
tmp1 = mm_result + bias1  # op_type_list: [elem]; tmp1.shape=(256, 512), tmp1.dtype=float32
tmp2 = tmp1 + bias2  # op_type_list: [elem]; tmp2.shape=(256, 512), tmp2.dtype=float32
output = tmp2 + bias3  # op_type_list: [elem]; output.shape=(256, 512), output.dtype=float32
# PART[1]: LLM_HINT_END
```

#### all_elem_fusion 反例 1：包含 matmul（不适用本策略）
```python
# 错误：不应该用 all_elem_fusion 融合整个片段
# 正确做法：将 matmul 和 elem 分开，只融合 elem 部分（如示例3）
h = torch.matmul(x, weight)  # op_type_list: [matmul] (不是 elem)
output = h + bias  # op_type_list: [elem]
```

#### all_elem_fusion 反例 2：包含 reduction（不适用本策略）
```python
# 错误：不应该用 all_elem_fusion 融合整个片段
# elem 和 reduce 必须分开处理
x_scaled = x * 2.0  # op_type_list: [elem]
output = torch.sum(x_scaled, dim=-1)  # op_type_list: [reduce] (不是 elem)
```

#### all_elem_fusion 反例 3：不要拆分连续的 elementwise 操作
```python
# 错误：将连续的 elementwise 拆成多个 PART
# PART[1]: LLM_HINT_START
x1 = input * 2.0  # op_type_list: [elem]
x2 = x1 + bias  # op_type_list: [elem]
# PART[1]: LLM_HINT_END

# PART[2]: LLM_HINT_START
output = torch.relu(x2)  # op_type_list: [elem]
# PART[2]: LLM_HINT_END

# 正确：应该将所有连续的 elementwise 操作融合到一个 PART
# PART[1]: LLM_HINT_START
# include_op_types: [elem, elem, elem]
x1 = input * 2.0  # op_type_list: [elem]
x2 = x1 + bias  # op_type_list: [elem]
output = torch.relu(x2)  # op_type_list: [elem]
# PART[1]: LLM_HINT_END
```
