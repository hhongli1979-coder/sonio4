# 循环层级融合策略（CUDA A100）

## 目的
识别可以共享循环结构的独立操作，在生成 Triton kernel 时合并循环，提升并行度和缓存利用率。

## 适用范围
- framework: torch
- backend: cuda
- arch: a100

## 融合模式

### 1. 独立的归一化操作
```python
# 模式：多个独立的 layer norm
y1 = F.layer_norm(x1, normalized_shape, weight, bias, eps)
y2 = F.layer_norm(x2, normalized_shape, weight, bias, eps)
y3 = F.layer_norm(x3, normalized_shape, weight, bias, eps)
# 优化建议：共享外层循环，批量处理

# 模式：多个独立的 batch norm
y1 = F.batch_norm(x1, running_mean, running_var, weight, bias)
y2 = F.batch_norm(x2, running_mean, running_var, weight, bias)
# 优化建议：共享循环结构
```

### 2. 相同 shape 的独立操作
```python
# 模式：多个独立的 element-wise 操作序列
# 每个序列处理不同的输入，但 shape 相同
y1 = torch.relu(x1 * scale1 + bias1)
y2 = torch.relu(x2 * scale2 + bias2)
y3 = torch.relu(x3 * scale3 + bias3)
# 优化建议：生成单个 kernel，共享循环边界
```

### 3. 独立的规约操作
```python
# 模式：多个独立的 sum/mean
s1 = x1.sum(dim=-1)
s2 = x2.sum(dim=-1)
s3 = x3.sum(dim=-1)
# 优化建议：共享外层循环和规约逻辑

# 模式：不同类型但相同维度的规约
mean_val = x.mean(dim=-1)
max_val = x.max(dim=-1).values
min_val = x.min(dim=-1).values
# 优化建议：单次遍历完成所有规约
```

### 4. 独立的 Softmax 操作
```python
# 模式：多个独立的 softmax
y1 = F.softmax(x1, dim=-1)
y2 = F.softmax(x2, dim=-1)
y3 = F.softmax(x3, dim=-1)
# 优化建议：共享循环和规约结构
```

## 融合条件
1. **循环边界相同**：所有操作的循环范围一致
2. **无循环依赖**：操作之间无数据依赖
3. **访问模式兼容**：内存访问模式不冲突
4. **寄存器压力可控**：融合后不会导致寄存器溢出
5. **共享内存足够**：如果需要共享内存，容量足够

## 何时不融合

### 1. 循环边界不同
```python
y1 = x1.sum(dim=-1)  # shape: [N, M] -> [N]
y2 = x2.sum(dim=-2)  # shape: [N, M] -> [M]
# 规约维度不同，循环结构不兼容
```

### 2. 有数据依赖
```python
y1 = x.sum(dim=-1)
y2 = (x / y1.unsqueeze(-1)).sum(dim=-1)
# y2 依赖 y1，不能并行
```

### 3. 访问模式冲突
```python
y1 = x.transpose(0, 1).sum(dim=-1)
y2 = x.sum(dim=-1)
# 访问模式不同，融合可能降低效率
```

### 4. 寄存器压力过大
```python
# 融合过多操作导致寄存器溢出
y1 = complex_op1(x1)  # 需要大量寄存器
y2 = complex_op2(x2)  # 需要大量寄存器
# 融合可能导致性能下降
```

## 融合收益
- **提升并行度**：更好地利用 GPU 的并行计算能力
- **改善缓存命中**：数据在缓存中的时间更长
- **减少 kernel 启动**：N 个独立 kernel → 1 个融合 kernel
- **降低内存带宽**：共享数据只加载一次

## 注释约定

### 独立归一化融合
```python
# LLM_HINT_START
# 优化建议: Loop Fusion - Independent LayerNorm
# 3 个独立的 layer norm 可共享循环结构
# 收益: 减少 2 次 kernel 启动，提升缓存命中率
y1 = F.layer_norm(x1, normalized_shape, weight, bias, eps)
y2 = F.layer_norm(x2, normalized_shape, weight, bias, eps)
y3 = F.layer_norm(x3, normalized_shape, weight, bias, eps)
# LLM_HINT_END
```

### 独立规约融合
```python
# LLM_HINT_START
# 优化建议: Loop Fusion - Multiple Reductions
# 多个规约操作可在单次遍历中完成
# 收益: 减少 2 次数据加载，提升内存带宽利用率
mean_val = x.mean(dim=-1)
max_val = x.max(dim=-1).values
min_val = x.min(dim=-1).values
# LLM_HINT_END
```

### 相同 shape 操作融合
```python
# LLM_HINT_START
# 优化建议: Loop Fusion - Same Shape Operations
# 3 个相同 shape 的操作序列可共享循环
# 收益: 减少 2 次 kernel 启动
y1 = torch.relu(x1 * scale1 + bias1)
y2 = torch.relu(x2 * scale2 + bias2)
y3 = torch.relu(x3 * scale3 + bias3)
# LLM_HINT_END
```

## 参考实现位置（PyTorch TensorExpr）
- `torch/csrc/jit/tensorexpr/loopnest.cpp`: `fuseLoops()` 实现
- `torch/csrc/jit/tensorexpr/kernel.cpp`: `fuseAllLoops()` 递归融合
- TensorExpr 的循环融合条件检查逻辑

