# Elemwise 融合策略（CUDA A100）

目的：为 CUDA A100 GPU 提供元素级算子融合优化建议。

适用范围：
- framework: torch
- backend: cuda
- arch: a100
- dsl: triton, cuda_c, tilelang_cuda

基本准则：
- 可融合对象：逐元素加减乘除、逐元素激活（relu/silu/gelu/swiglu）、逐元素广播兼容的线性变换
- 融合收益倾向：
  - 减少中间张量的物化，降低 Global Memory 访问
  - 减少 kernel 启动开销
  - 充分利用 A100 的 SM（Streaming Multiprocessor）
  - 考虑 GPU 的内存层次结构（Registers -> Shared Memory -> Global Memory）

必要条件：
- 所有参与融合的 op 均为逐元素（无规约维度）
- shape 可在广播后对齐（按框架默认广播规则）
- dtype 组合允许（fp16/fp32/bf16/tf32）
- 符合 CUDA GPU 的计算特性

CUDA A100 特性：
- Ampere 架构：支持 TF32、BF16 等新数据类型
- 内存层次: Registers -> Shared Memory -> L2 Cache -> Global Memory
- SM: 108个流式多处理器，每个有 64KB Shared Memory
- 融合优势: 减少数据在 Global Memory 和 SM 之间的搬运

不建议融合的情形：
- 会导致额外的非对齐访问或明显降低带宽利用
- 需跨设备拷贝
- 会破坏已知的算子库特化（如 cuBLAS、cuDNN 的优化算子）
- 超出 Shared Memory 容量导致频繁换入换出

注释约定：
- 使用 LLM_HINT_START/END 包裹建议块
- 在语句尾部附 shape/dtype 注释
- 标注 CUDA GPU 特定的优化机会

示例提示：
```
# LLM_HINT_START
# CUDA A100 优化建议: Elementwise Fusion
# 下面的算子序列可融合为单个 kernel，减少 Global Memory 访问
# 建议使用 triton 或 cuda_c 实现
# x = a + b  # shape: [N, M], dtype: float16
# y = x * c  # shape: [N, M], dtype: float16
# z = relu(y)  # shape: [N, M], dtype: float16
# LLM_HINT_END
```

实现说明：本策略文档只提供标注与建议，不直接改变执行逻辑。

