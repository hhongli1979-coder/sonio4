# Elemwise 融合策略（简版，用于测试）

目的：作为 GraphPlanAgent 的最小策略样例，标注可融合的**纯逐元素算子**组合。

适用范围：
- framework: torch（示例），亦可扩展到 mindspore/numpy
- backend: cpu

**⚠️ 重要限制**：本策略**仅适用于纯 elementwise 算子之间的融合**。请认真识别哪些是 elementwise 算子。
- ✅ 适用：`x = a + b; y = x * c; z = relu(y)` (全是 elementwise，输入输出 shape 相同)
- ❌ 不适用：`h = matmul(x, w); y = h + b` (matmul 不是 elementwise，本策略不处理)
- ❌ 不适用：`y = x * 2; z = torch.sum(y, dim=-1)` (sum 是 reduction，本策略不处理)
- **本策略方案不适用于涉及 matmul/conv/reduction 等非 elementwise 算子的场景**

基本准则：
- 可融合对象：逐元素加减乘除、逐元素激活（relu/silu/gelu 的近似形态）、逐元素广播兼容的线性变换
- **不可融合对象**：
  - 模板算子：matmul、bmm、conv 等
  - 规约算子：sum、mean、max、min 等（涉及维度规约）
  - 形状变换：reshape、permute、transpose 等
- 融合收益倾向：
  - 尽量减少中间张量的物化
  - 减少 kernel 启动开销
  - 与张量访问模式（stride/contiguity）兼容

必要条件（简化）：
- 所有参与融合的 op 均为逐元素（无规约维度）
- shape 可在广播后对齐（按框架默认广播规则）
- dtype 组合允许（例如 fp16 链路保持不需要升精，或允许在策略中声明“可接受上采样/降精”）

不建议融合的情形：
- 会导致额外的非对齐访问或明显降低带宽利用
- 需跨设备/跨内存区域拷贝

注释约定：
- 使用 LLM_HINT_START/END 包裹建议块
- 在语句尾部附 shape/dtype 注释（由 Analyzer 推断）

示例提示：
```
# LLM_HINT_START
"""
下面的算子是标准的可以elem融合的算子，建议生成融合kernel替换
"""
# x = a + b  # shape: [N, M], dtype: float16
# y = x + c  # shape: [N, M], dtype: float16
# LLM_HINT_END
```

实现说明：本策略文档只提供标注与建议，不直接改变执行逻辑。
