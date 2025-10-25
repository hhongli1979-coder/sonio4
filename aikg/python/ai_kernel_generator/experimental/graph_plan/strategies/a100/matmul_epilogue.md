# Matmul + Epilogue 融合策略（CUDA A100）

## 目的
专门针对 matmul/bmm 算子的 epilogue 融合模式识别。

## 适用范围
- framework: torch
- backend: cuda
- arch: a100

## 典型 Matmul Epilogue 模式
以下列举常见模式，其他 matmul epilogue 组合由 Agent 自行判断：

### 1. Matmul + Bias + Activation
```python
# 最常见的融合模式
Y = torch.relu(X @ W + bias)
Y = torch.gelu(X @ W + bias)
Y = F.silu(X @ W + bias)
# 融合为: matmul 模板的 epilogue
```

### 2. Matmul + Elementwise
```python
# 缩放、偏移等
Y = (X @ W) * scale + offset
Y = (X @ W) / temperature
# 融合为: matmul 模板的 epilogue
```

### 3. Matmul + Residual
```python
# 残差连接
Y = X @ W + residual  # residual 与 X 同 shape
# 融合为: matmul 模板的 epilogue
```

## 融合条件
1. **单消费者**: matmul 输出只被 epilogue 使用一次
2. **逐元素操作**: bias/activation/scale 等（其他逐元素操作由 Agent 自行判断）
3. **shape 兼容**: epilogue 输入与 matmul 输出 shape 一致或可广播
4. **无规约**: epilogue 不包含 sum/mean 等规约操作

## 何时不融合

### 1. Matmul 输出多次使用
```python
tmp = X @ W
y1 = tmp + bias
y2 = tmp * scale  # tmp 有 2 个消费者，应材料化
```

### 2. Epilogue 包含规约
```python
Y = (X @ W).sum(dim=-1)  # 规约不是 epilogue
Y = torch.softmax(X @ W, dim=-1)  # softmax 包含规约
```

### 3. 复杂广播/索引
```python
Y = (X @ W)[:, :, None] * Z  # 复杂索引不融合
```


## Back-to-Back GEMM（b2b_gemm_pass）
```python
# 两个连续 matmul
Y = (X @ W1) @ W2
# Inductor 有专门的 b2b_gemm_pass（默认关闭）
# 可考虑融合，但需权衡与 cuBLAS 的性能对比
```

## 融合收益
- **减少 matmul 输出写回**: 最大收益点
- **降低 kernel 启动**: matmul + epilogue → 1 个 kernel
- **提升 cache 命中**: 中间结果留在寄存器/L2

## 注释约定
```python
# LLM_HINT_START
# 优化建议: Matmul + Epilogue Fusion
# matmul 后的 bias 与 gelu 可融合为模板 epilogue
# 收益: 减少 matmul 输出的全局内存写回
Y = torch.gelu(X @ W + bias)  # shape: [batch, seq, hidden]
# LLM_HINT_END
```

## 参考实现位置（PyTorch Inductor）
- `torch/_inductor/kernel/mm.py`: matmul 模板与 epilogue 实现
- `torch/_inductor/fx_passes/b2b_gemm.py`: back-to-back GEMM pass
- `torch/_inductor/config.py`: `b2b_gemm_pass`, `benchmark_epilogue_fusion`


