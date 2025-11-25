# Reduction 融合策略（CUDA A100）

## 目的
识别规约算子与其前后逐元素操作的融合机会，减少中间张量物化。

## 适用范围
- framework: torch
- backend: cuda
- arch: a100

## 可融合的规约类型
以下列举常见类型，其他规约模式由 Agent 自行判断：
- **规约算子**: sum, mean, max, min, prod, any, all 等
- **规约前的逐元素**: 乘缩放、加偏置、激活等
- **规约后的轻量逐元素**: 除以常数（mean）、clamp 等

## 融合模式（基于 Inductor 实际行为）

### 1. 规约前融合（Prologue）
```python
# 可融合
y = (x * scale + bias).sum(dim=-1)
# 等价于: 乘、加、规约 三步合并为一个 kernel
```

### 2. 规约后融合（Epilogue）
```python
# 可融合
s = x.sum(dim=-1)
y = s / N  # 除以常数可融合
```

### 3. 不建议融合
```python
# 规约后接复杂广播
s = x.sum(dim=-1, keepdim=True)  # [N, 1]
y = s.expand(N, M) * z  # 广播后再逐元素，不建议融合
```

## 融合条件
1. **规约维度明确**: 不涉及动态 shape 或复杂 view
2. **无别名/突变**: 规约输入输出无 inplace 修改
3. **共享数据分数**: 融合能节省的内存访问 ≥ 阈值
4. **不打断模板**: 如 softmax 等已有高效模板的不拆开

## 何时不融合
1. **规约后接复杂广播/索引**: 导致非合并访问
2. **规约维度极大**: 共享内存/同步开销过高
3. **多个下游消费者**: 规约结果被多处使用，应材料化一次

## 融合收益
- **减少中间张量**: 规约前后的临时张量无需写回全局内存
- **降低 kernel 启动**: N 步 → 1 步

## 注释约定
```python
# LLM_HINT_START
# 优化建议: Reduction + Elementwise Fusion
# 规约前的乘法与规约可融合为单个 kernel
# 收益: 减少 1 次中间张量写回
y = (x * scale).sum(dim=-1)  # shape: [N] ← [N, M]
# LLM_HINT_END
```

## 参考实现位置（PyTorch Inductor）
- `torch/_inductor/scheduler.py`: `can_fuse()` 对 reduction 的特殊处理
- `torch/_inductor/config.py`: `unroll_reductions_threshold`


