# Epilogue 融合策略（CUDA A100）

## 目的
识别模板算子（matmul/conv）后的逐元素操作，判断是否应融合为 epilogue。

## 适用范围
- framework: torch
- backend: cuda
- arch: a100

## 模板算子类型
以下列举常见类型，其他模板算子由 Agent 自行判断：
- **matmul/bmm**: `torch.matmul`, `@`, `torch.bmm` 等
- **conv**: `torch.conv2d`, `torch.conv3d` 等
- **其他模板**: 由 Inductor 模板系统覆盖的算子

## Epilogue 融合条件（基于 Inductor scheduler.py）
1. **单消费者**: epilogue 节点只被模板输出使用一次
2. **无别名/突变**: 无 inplace 修改
3. **逐元素操作**: bias add, activation, elementwise mul/add 等（其他逐元素操作由 Agent 自行判断）
4. **config.epilogue_fusion = True**: 全局开关启用

## 典型融合模式
```python
# 模式 1: matmul + bias + activation
Y = torch.relu(X @ W + bias)
# 融合为: matmul 模板的 epilogue

# 模式 2: matmul + elementwise
Y = (X @ W) * scale
# 融合为: matmul 模板的 epilogue

# 模式 3: conv + bias + activation
Y = torch.relu(torch.conv2d(X, W, bias))
# 融合为: conv 模板的 epilogue
```

## 何时不融合
1. **多个下游消费者**: matmul 输出被多处使用
   ```python
   tmp = X @ W
   y1 = tmp + bias
   y2 = tmp * scale  # tmp 有 2 个消费者，不融合
   ```

2. **epilogue 包含规约**: 
   ```python
   Y = (X @ W).sum(dim=-1)  # 规约不是 epilogue
   ```

3. **跨设备/dtype 转换**: 
   ```python
   Y = (X @ W).cpu()  # 跨设备不融合
   ```


## 融合收益
- **减少 matmul 输出写回**: 直接在寄存器/共享内存中完成 epilogue
- **降低 kernel 启动**: matmul + epilogue → 1 个 kernel


## 注释约定
```python
# LLM_HINT_START
# 优化建议: Epilogue Fusion
# matmul 后的 bias 与 relu 可融合为模板 epilogue
# 收益: 减少 matmul 输出的全局内存写回
Y = torch.relu(X @ W + bias)  # shape: [M, N]
# LLM_HINT_END
```

## 参考实现位置（PyTorch Inductor）
- `torch/_inductor/scheduler.py`: epilogue fusion 逻辑
- `torch/_inductor/config.py`: `epilogue_fusion`, `benchmark_epilogue_fusion`
- `torch/_inductor/choices.py`: `score_fusion()` 对模板的特殊处理


