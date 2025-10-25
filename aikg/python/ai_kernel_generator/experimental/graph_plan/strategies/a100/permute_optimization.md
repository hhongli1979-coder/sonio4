# Permute 优化策略（CUDA A100）

## 目的
识别可以消除或融合的 permute/transpose 操作，减少内存搬运开销。

## 适用范围
- framework: torch
- backend: cuda
- arch: a100

## 优化模式

### 1. Permute + Pointwise 融合
```python
# 模式：permute 后接逐元素操作
y = x.permute(0, 2, 1)
z = torch.relu(y)
# 优化建议：融合为单个 kernel，在 pointwise 中直接处理索引变换

# 模式：permute 后接多个逐元素操作
y = x.permute(0, 2, 1)
z1 = y * scale
z2 = torch.relu(z1)
# 优化建议：融合为单个 kernel，避免 y 的材料化
```

### 2. Permute + Matmul 融合
```python
# 模式：permute 后接 matmul
y = x.permute(0, 2, 1) @ W
# 优化建议：调整 matmul 的访问模式，避免显式 permute

# 模式：matmul 后接 permute
y = (X @ W).permute(0, 2, 1)
# 优化建议：调整 matmul 的输出布局
```

### 3. Transpose + Binary Op 融合
```python
# 模式：transpose 后与另一个张量运算
y = x.transpose(1, 2) + z
# 优化建议：如果 z 也需要 transpose，考虑融合
```

## 优化条件
1. **Permute 可融合**：
   - 下游操作是 pointwise（可在 kernel 中处理索引）
   - 下游操作是 matmul/conv（可调整访问模式）
   - Permute 只有单个消费者

2. **不建议优化**：
   - Permute 有多个下游消费者（应材料化一次）
   - Permute 涉及复杂的维度变换且下游无法高效处理

## 何时不优化

### 1. 多消费者场景
```python
y = x.permute(0, 2, 1)
z1 = y @ W1
z2 = y @ W2
# y 有 2 个消费者，应材料化
```

### 2. 复杂维度变换
```python
# 5D 张量的复杂 permute
y = x.permute(0, 3, 1, 4, 2)  # 可能难以在下游 kernel 中高效处理
```

### 3. Permute 改善访问模式
```python
# Permute 使后续访问更连续
y = x.permute(0, 2, 1)  # 使最后一维连续
z = y.sum(dim=-1)  # 连续访问，不应消除 permute
```

## 融合收益
- **消除内存写回**：避免 permute 中间结果的材料化
- **减少 kernel 启动**：permute + 下游操作 → 1 个 kernel
- **改善访问模式**：在某些情况下可以优化内存访问

## 注释约定

### Permute + Pointwise 融合
```python
# LLM_HINT_START
# 优化建议: Permute + Pointwise Fusion
# permute 后接 pointwise，可融合避免中间张量
# 收益: 减少 1 次内存写回
y = x.permute(0, 2, 1)
z = torch.relu(y)
# 建议：生成单个 Triton kernel，在 pointwise 中处理索引变换
# LLM_HINT_END
```

### Permute + Matmul 融合
```python
# LLM_HINT_START
# 优化建议: Permute + Matmul Fusion
# permute 后接 matmul，可调整 matmul 访问模式
# 收益: 减少 1 次内存写回
y = x.permute(0, 2, 1) @ W
# 建议：调整 matmul kernel 的输入访问模式
# LLM_HINT_END
```

## 参考实现位置（PyTorch JIT）
- `torch/csrc/jit/runtime/static/passes.cpp`: `EliminateExtraPermuteOps()`
- `torch/csrc/jit/passes/peephole.cpp`: Permute 优化相关 pass

