# Elemwise 融合策略（Ascend910B4）

目的：为 Ascend910B4 架构提供元素级算子融合优化建议。

适用范围：
- framework: torch, mindspore
- backend: ascend
- arch: ascend910b4
- dsl: triton, triton-russia, tilelang_npuir

基本准则：
- 可融合对象：逐元素加减乘除、逐元素激活（relu/silu/gelu/swiglu）、逐元素广播兼容的线性变换
- 融合收益倾向：
  - 减少中间张量的物化，降低 HBM 访问
  - 减少 kernel 启动开销
  - 充分利用 Ascend NPU 的向量计算单元
  - 考虑 NPU 的内存层次结构（L0/L1 Buffer）

必要条件：
- 所有参与融合的 op 均为逐元素（无规约维度）
- shape 可在广播后对齐（按框架默认广播规则）
- dtype 组合允许（fp16/fp32/bf16）
- 符合 Ascend NPU 的计算特性

Ascend910B4 特性：
- AI Core: 支持高效的向量和矩阵运算
- 内存层次: L0 Buffer(每个AI Core) -> L1 Buffer(共享) -> HBM
- 融合优势: 减少数据在不同内存层次间的搬运

不建议融合的情形：
- 会导致额外的非对齐访问或明显降低带宽利用
- 需跨设备/跨内存区域拷贝
- 会破坏已知的算子库特化（如 CANN 库中的优化算子）
- 超出 L0 Buffer 容量导致频繁换入换出

注释约定：
- 使用 LLM_HINT_START/END 包裹建议块
- 在语句尾部附 shape/dtype 注释
- 标注 Ascend NPU 特定的优化机会

示例提示：
```
# LLM_HINT_START
"""
Ascend910B4 优化建议: Elementwise Fusion
下面的算子序列可融合为单个 kernel，减少 HBM 访问
建议使用 triton 或 tilelang_npuir 实现
"""
# x = a + b  # shape: [N, M], dtype: float16
# y = x * c  # shape: [N, M], dtype: float16
# z = relu(y)  # shape: [N, M], dtype: float16
# LLM_HINT_END
```

实现说明：本策略文档只提供标注与建议，不直接改变执行逻辑。

