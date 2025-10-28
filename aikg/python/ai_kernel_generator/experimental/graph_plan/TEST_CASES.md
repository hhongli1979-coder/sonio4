# GraphPlan Ascend910B4 测试用例 (精简版)

## 📊 总览

本测试集包含 **11 个测试用例**，完整覆盖 **7 个优化策略**。相比原始 16 个用例，已优化合并相似场景，保持策略完整覆盖的同时减少冗余。

---

## 🎯 测试用例列表

### **Case 1: 基础融合 - Elementwise + Matmul + Reduction**
- **覆盖策略**: `elemwise_fusion`, `epilogue_fusion`
- **场景**: 标量乘法 → 加法 → sigmoid → matmul → relu → sum
- **张量尺寸**: (1000, 8192)
- **关键点**: 测试基本多算子融合能力

### **Case 2: LayerNorm + Linear + GELU**
- **覆盖策略**: `elemwise_fusion`, `matmul_epilogue`
- **场景**: Transformer FFN 典型模式
- **张量尺寸**: (512, 4096)
- **关键点**: 归一化 + 线性层 + 激活融合

### **Case 3: Attention Score 计算**
- **覆盖策略**: `matmul_epilogue`, `reduction_fusion`
- **场景**: Q@K^T + 缩放 + Mask + Softmax
- **张量尺寸**: (32, 16, 512, 64) - 多头注意力
- **关键点**: 复杂 attention 机制融合

### **Case 4: Residual + BatchNorm + ReLU**
- **覆盖策略**: `epilogue_fusion`, `elemwise_fusion`
- **场景**: ResNet 风格残差连接
- **张量尺寸**: (1024, 2048)
- **关键点**: 残差连接 + 归一化融合

### **Case 5: SwiGLU 激活函数**
- **覆盖策略**: `matmul_epilogue`, `elemwise_fusion`
- **场景**: LLaMA 使用的激活函数
- **张量尺寸**: (2048, 4096) → (2048, 11008)
- **关键点**: 双分支 matmul + SiLU 激活

### **Case 6: RMSNorm + QKV Projection**
- **覆盖策略**: `elemwise_fusion`, `matmul_epilogue`
- **场景**: 现代 Transformer 常用组合
- **张量尺寸**: (1024, 4096) → (1024, 12288)
- **关键点**: RMSNorm + 三路投影融合

### **Case 7: 复杂 Elementwise 链 + Reduction Prologue** ⭐ 合并
- **覆盖策略**: `elemwise_fusion`, `reduction_fusion`
- **场景**: 
  - Path 1: 长链条 elementwise 操作（matmul + mask + GELU + scale）
  - Path 2: 规约前的 elementwise 融合（scale + bias + relu + sum）
- **张量尺寸**: (512, 2048)
- **关键点**: 两种 reduction fusion 模式

### **Case 8: Fused MLP + Back-to-Back Matmul** ⭐ 合并
- **覆盖策略**: `matmul_epilogue`, `epilogue_fusion`
- **场景**:
  - Path 1: 两层 Linear + ReLU + pooling
  - Path 2: 连续两个 matmul + epilogue
- **张量尺寸**: (256, 512, 1024)
- **关键点**: 多层 matmul 融合策略

### **Case 9: Permute 优化** ⭐ 合并
- **覆盖策略**: `permute_optimization`
- **场景**:
  - Path 1: Permute + Pointwise (mul + add + relu)
  - Path 2: Permute + Matmul + epilogue
- **张量尺寸**: (64, 512, 1024)
- **关键点**: 两种 permute 消除方式

### **Case 10: Horizontal + Cat Fusion** ⭐ 合并
- **覆盖策略**: `horizontal_batch_fusion`
- **场景**:
  - Path 1: 多个独立操作共享输入 (mul, add, relu, sigmoid)
  - Path 2: Cat 拼接 + pointwise 操作
- **张量尺寸**: (512, 1024)
- **关键点**: 水平融合与 cat 融合

### **Case 11: Loop Fusion** ⭐ 合并
- **覆盖策略**: `loop_fusion`
- **场景**:
  - Path 1: 3 个独立 LayerNorm (循环层级融合)
  - Path 2: 多种规约操作 (mean, max, min, sum)
- **张量尺寸**: (256/1024, 512)
- **关键点**: 循环结构共享与批量处理

---

## 📈 策略覆盖统计

| 策略 | 覆盖测试用例 | 状态 |
|------|------------|------|
| `elemwise_fusion` | 1, 2, 4, 5, 6, 7 | ✅ 6 个用例 |
| `epilogue_fusion` | 1, 4, 8 | ✅ 3 个用例 |
| `matmul_epilogue` | 1, 2, 3, 5, 6, 8 | ✅ 6 个用例 |
| `reduction_fusion` | 3, 7 | ✅ 2 个用例 |
| `permute_optimization` | 9 | ✅ 1 个用例 |
| `horizontal_batch_fusion` | 10 | ✅ 1 个用例 |
| `loop_fusion` | 11 | ✅ 1 个用例 |

**覆盖率**: 7/7 策略 (100%)

---

## 🔄 合并说明

从 16 个用例精简到 11 个用例，合并策略：

1. **Case 7** = 原 Case 7 (复杂 Elementwise 链) + 原 Case 15 (Reduction Prologue)
   - 合并理由：都是 reduction_fusion 策略，一个测试规约链，一个测试规约前融合

2. **Case 8** = 原 Case 8 (Fused MLP) + 原 Case 16 (Back-to-Back Matmul)
   - 合并理由：都是多层 matmul 场景，测试 matmul_epilogue 策略

3. **Case 9** = 原 Case 9 (Permute + Pointwise) + 原 Case 10 (Permute + Matmul)
   - 合并理由：都是 permute_optimization 策略的两种典型场景

4. **Case 10** = 原 Case 11 (Horizontal Fusion) + 原 Case 12 (Cat + Pointwise)
   - 合并理由：都属于 horizontal_batch_fusion 策略

5. **Case 11** = 原 Case 13 (多个 LayerNorm) + 原 Case 14 (多个规约)
   - 合并理由：都是 loop_fusion 策略的典型应用

---

## 🚀 使用方法

### 1. 列出所有测试用例
```bash
python test_graph_plan.py --backend ascend --list-cases
```

输出示例：
```
================================================================================
Ascend910B4 可用测试用例列表
================================================================================
Case  1: 基础融合 - Elementwise + Matmul + Reduction        [elemwise_fusion, epilogue_fusion]
Case  2: LayerNorm + Linear + GELU                         [elemwise_fusion, matmul_epilogue]
...
Case 11: Loop Fusion (LayerNorm + Reduction)              [loop_fusion]
================================================================================
```

### 2. 运行单个测试用例
```bash
# 运行 Case 1 (默认)
python test_graph_plan.py --backend ascend

# 运行 Case 9 (Permute 优化)
python test_graph_plan.py --backend ascend --case 9

# 运行 Case 11 (Loop Fusion)
python test_graph_plan.py --backend ascend --case 11
```

### 3. 运行所有测试用例
```bash
python test_graph_plan.py --backend ascend --all-cases
```

---

## ✨ 合并优势

1. **减少测试时间**: 从 16 个减少到 11 个，节省约 30% 运行时间
2. **保持完整覆盖**: 所有 7 个策略仍然得到完整覆盖
3. **更真实场景**: 合并后的用例更接近真实模型中多种优化策略共存的情况
4. **Shape 合理**: 所有合并后的 shape 都经过验证，确保正确对应

---

## 📝 注意事项

1. 合并的测试用例包含两个独立的 Path，每个 Path 测试不同的策略
2. 所有 shape 在合并时都已验证，确保维度匹配
3. 结果通过加权方式合并，保证两个 Path 都会被执行
4. 每个测试用例的复杂度仍然在合理范围内

---

## 🎯 推荐测试顺序

建议按以下顺序运行测试，从简单到复杂：

1. **Case 1** - 基础融合（理解基本流程）
2. **Case 2** - LayerNorm + GELU（常见 Transformer 组件）
3. **Case 5** - SwiGLU（LLaMA 激活函数）
4. **Case 6** - RMSNorm + QKV（现代 Transformer）
5. **Case 3** - Attention Score（完整 Attention 机制）
6. **Case 7** - Elementwise + Reduction（复杂融合）
7. **Case 9** - Permute 优化（内存布局优化）
8. **Case 10** - Horizontal + Cat（并行融合）
9. **Case 11** - Loop Fusion（循环优化）
10. **Case 4** - Residual + BatchNorm（ResNet 组件）
11. **Case 8** - MLP + Back-to-Back Matmul（多层融合）

