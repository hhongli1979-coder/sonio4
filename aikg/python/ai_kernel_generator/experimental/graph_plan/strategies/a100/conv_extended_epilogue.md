# 卷积扩展 Epilogue 融合策略（CUDA A100）

## 目的
识别卷积后可以融合的更多操作，超越标准的 conv + bias + activation 模式。

## 适用范围
- framework: torch
- backend: cuda
- arch: a100

## 扩展融合模式

### 1. Conv + BatchNorm + Activation
```python
# 标准模式
y = F.relu(F.batch_norm(F.conv2d(x, w, bias), running_mean, running_var, bn_weight, bn_bias))
# 优化建议：融合为单个 kernel
# 注意：推理时 BN 可以折叠到 conv 权重中
```

### 2. Conv + Activation + Residual
```python
# 模式：ResNet 风格的残差连接
y = F.relu(F.conv2d(x, w, bias) + residual)
# 优化建议：融合为 conv epilogue

# 模式：带 projection 的残差
y = F.relu(F.conv2d(x, w1, bias1) + F.conv2d(residual, w2, bias2))
# 优化建议：两个 conv 可能需要分别处理，但 add + relu 可融合到第一个 conv
```

### 3. Conv + Clamp/ReLU6
```python
# 模式：MobileNet 风格的 ReLU6
y = torch.clamp(F.conv2d(x, w, bias), 0, 6)
# 优化建议：融合为 conv epilogue

# 模式：带 scale 的 clamp
y = torch.clamp(F.conv2d(x, w, bias) * scale, min_val, max_val)
# 优化建议：scale 和 clamp 都融合到 epilogue
```

### 4. Conv + Pooling（谨慎使用）
```python
# 模式：conv 后接 non-overlapping pooling
y = F.max_pool2d(F.conv2d(x, w, bias), kernel_size=2, stride=2)
# 优化建议：仅在以下情况考虑融合：
#   1. stride = kernel_size（窗口不重叠）
#   2. feature map 很小（例如 ≤ 14x14）
#   3. 内存带宽是主要瓶颈
# 注意：大多数情况下，分离的 pooling 更高效

# 不建议融合的情况：
y = F.max_pool2d(F.conv2d(x, w, bias), kernel_size=3, stride=2)
# overlapping pooling 融合会显著降低 conv 性能
```

### 5. Conv + Element-wise Binary Op
```python
# 模式：conv 后与另一张量相乘
y = F.conv2d(x, w, bias) * scale_map
# 优化建议：如果 scale_map 是广播兼容的，可融合

# 模式：conv 后与另一张量相加（非残差）
y = F.conv2d(x, w, bias) + bias_map
# 优化建议：可融合为 epilogue
```

### 6. Conv + 多个 Element-wise 操作
```python
# 模式：conv 后接多个逐元素操作
y = torch.clamp(F.conv2d(x, w) * scale + bias, 0, 6)
# 优化建议：scale、bias、clamp 都融合到 epilogue

# 模式：conv + 复杂激活
y = F.silu(F.conv2d(x, w, bias) * gate)
# 优化建议：乘法和 silu 融合到 epilogue
```

## 融合条件
1. **单消费者**：conv 输出只被 epilogue 操作使用一次
2. **shape 兼容**：epilogue 操作的输入 shape 与 conv 输出兼容
3. **无复杂控制流**：epilogue 中无条件分支（除了简单的 clamp/relu）
4. **内存访问规则**：epilogue 操作的访问模式规则（如广播）
5. **寄存器压力可控**：融合后不会导致寄存器溢出

## 何时不融合

### 1. Conv 输出多次使用
```python
conv_out = F.conv2d(x, w, bias)
y1 = F.relu(conv_out)
y2 = F.sigmoid(conv_out)
# conv_out 有 2 个消费者，应材料化
```

### 2. Epilogue 包含规约
```python
y = F.conv2d(x, w, bias).mean(dim=(2, 3))
# 空间维度的规约不适合作为 epilogue
```

### 3. Epilogue 访问其他大张量
```python
y = F.conv2d(x, w, bias) * large_feature_map
# 如果 large_feature_map 很大，融合可能增加内存压力
```

### 4. Pooling 操作（大多数情况）
```python
# 大 feature map 的 pooling
y = F.max_pool2d(F.conv2d(x, w, bias), kernel_size=3, stride=2)
# pooling 很轻量，分离执行通常更高效

# Adaptive pooling
y = F.adaptive_avg_pool2d(F.conv2d(x, w, bias), (7, 7))
# adaptive pooling 涉及复杂计算，不适合融合
```

## 融合收益
- **减少 conv 输出写回**：最大收益点，避免大张量的内存写回
- **降低 kernel 启动**：conv + epilogue → 1 个 kernel
- **提升缓存利用**：conv 输出直接在寄存器/共享内存中使用
- **端到端延迟降低**：特别是对于小 batch size

## 注释约定

### Conv + BN + Activation
```python
# LLM_HINT_START
# 优化建议: Conv Extended Epilogue - BN + Activation
# conv + batch_norm + relu 可融合为单个 kernel
# 收益: 减少 conv 输出的内存写回（通常是大张量）
y = F.relu(F.batch_norm(F.conv2d(x, w, bias), running_mean, running_var, bn_weight, bn_bias))
# LLM_HINT_END
```

### Conv + Clamp
```python
# LLM_HINT_START
# 优化建议: Conv Extended Epilogue - Clamp (ReLU6)
# conv + clamp 可融合为 conv epilogue
# 收益: 减少 1 次内存写回
y = torch.clamp(F.conv2d(x, w, bias), 0, 6)
# LLM_HINT_END
```

### Conv + Pooling（特殊情况）
```python
# LLM_HINT_START
# 优化建议: Conv Extended Epilogue - Pooling (谨慎)
# 仅在 feature map 很小且 stride=kernel_size 时考虑融合
# 注意: 大多数情况下分离执行更高效，因为 pooling 很轻量
# 收益: 减少小张量的内存写回（通常收益有限）
y = F.max_pool2d(F.conv2d(x, w, bias), kernel_size=2, stride=2)  # 仅当 conv 输出 ≤ 14x14
# LLM_HINT_END
```

### Conv + 多个 Element-wise
```python
# LLM_HINT_START
# 优化建议: Conv Extended Epilogue - Multiple Elementwise
# conv 后的 scale、bias、clamp 可全部融合
# 收益: 减少 3 次内存写回
y = torch.clamp(F.conv2d(x, w) * scale + bias, 0, 6)
# LLM_HINT_END
```

## 参考实现位置（PyTorch TensorExpr）
- `torch/csrc/jit/tensorexpr/kernel.cpp`: `FuseConvWithEltwise()` 实现
- TensorExpr 的 conv 优化 pass
- cuDNN 的 conv fusion API

