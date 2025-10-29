# Elementwise 融合策略（CUDA A100）

## 目的
识别可融合的**纯逐元素算子序列**，减少中间张量物化与 kernel 启动开销。

## 适用范围
- framework: torch
- backend: cuda
- arch: a100

**⚠️ 重要限制**：本策略**仅适用于纯 elementwise 算子之间的融合**。请认真识别哪些是 elementwise 算子。
- ✅ 适用：`x = a + b; y = x * c; z = relu(y)` (全是 elementwise，输入输出 shape 相同)
- ❌ 不适用：`h = matmul(x, w); y = h + b` (matmul 不是 elementwise，本策略不处理)
- ❌ 不适用：`y = x * 2; z = torch.sum(y, dim=-1)` (sum 是 reduction，本策略不处理)
- **本策略方案不适用于涉及 matmul/conv/reduction 等非 elementwise 算子的场景**

## 可融合的算子类型
以下列举常见类型，其他逐元素运算由 Agent 自行判断：
- **逐元素二元运算**: add, sub, mul, div, pow 等
- **逐元素一元运算**: neg, abs, sqrt, exp, log, sin, cos, tanh, sigmoid 等
- **激活函数**: relu, gelu, silu, swiglu, leaky_relu 等
- **其他逐元素操作**: clamp, where, maximum, minimum 等
- **广播兼容的操作**: 只要广播后 shape 一致即可融合

**注意**：以下**不是** elementwise 算子，不属于本策略范畴：
- **模板算子**: matmul、bmm、conv 等
- **规约算子**: sum、mean、max、min、any、all 等（涉及维度规约）
- **形状变换**: reshape、permute、transpose 等（改变数据布局）

## 融合条件（基于 Inductor scheduler.py: can_fuse）
1. **设备一致**: 所有节点在同一 CUDA 设备
2. **无别名/突变**: 不涉及 inplace 修改或别名冲突
3. **共享数据分数**: 融合能节省的内存访问 ≥ `score_fusion_memory_threshold`（默认 10）
4. **shape 兼容**: 广播后维度对齐
5. **dtype 安全**: 避免不必要的类型转换往返

## 何时不融合（Inductor 实际约束）
1. **共享数据分数过低**: 两节点几乎无共享输入，融合收益 < 10
2. **跨设备**: CPU ↔ CUDA 张量不融合
3. **别名/突变**: 有 inplace 操作或输出被多处修改
4. **超过融合上限**: `max_fusion_size`（默认 64 个节点）
5. **规模过小**: 极小张量融合反而增加调度开销

## 融合收益
- **减少全局内存写回**: N 个逐元素操作融合后只写回 1 次
- **降低 kernel 启动**: N 次启动 → 1 次启动
- **提升 L2 缓存命中**: 中间结果留在寄存器/L2

## 注释约定
在代码中用 `LLM_HINT_START/END` 标注可融合的逐元素序列：

```python
# LLM_HINT_START
# 优化建议: Elementwise Fusion
# 以下 4 个逐元素操作可融合为单个 kernel
# 收益: 减少 3 次中间张量写回，降低 3 次 kernel 启动
x = a + b      # shape: [N, M], dtype: fp16
y = x * c      # shape: [N, M], dtype: fp16
z = torch.relu(y)
w = z - d
# LLM_HINT_END
```

## 参考实现位置（PyTorch Inductor）
- `torch/_inductor/scheduler.py`: `can_fuse()`, `score_fusion_memory()`
- `torch/_inductor/choices.py`: `score_fusion()`
- `torch/_inductor/config.py`: `max_fusion_size`, `score_fusion_memory_threshold`
