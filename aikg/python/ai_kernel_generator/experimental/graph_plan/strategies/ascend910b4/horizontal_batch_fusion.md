# Horizontal & Batch Fusion 策略（Ascend910B4）

## 目的
识别可以水平融合（同级节点）或批量执行（多个相似算子）的模式，减少 kernel 启动与内存访问。

## 适用范围
- framework: torch, mindspore
- backend: ascend
- arch: ascend910b4

## 1. Horizontal Fusion（水平融合）

### 定义
**同级节点**（无依赖关系）共享输入时，可融合为单个 kernel。

### 典型模式
```python
# 模式：多个独立的 elementwise 操作共享输入
y1 = x * 2.0
y2 = x + 1.0
y3 = torch.relu(x)
# 三个操作无依赖，但都读取 x，可水平融合
```

### 融合条件
1. **共享数据分数**: 节点间共享输入的内存访问量 ≥ 阈值（默认 10）
2. **无依赖关系**: node1 不依赖 node2，node2 不依赖 node1
3. **距离不远**: 节点在图中距离不太远，避免增加峰值内存
4. **不超过融合上限**: 融合后总节点数合理

### 何时不融合
```python
# 不融合：节点距离太远
x = input
# ... 中间很多操作 ...
y1 = x * 2.0  # 距离太远，融合会增加 x 的生命周期
```

### 融合收益
- **减少重复读取**: 共享输入只从内存读一次
- **降低 kernel 启动**: N 个独立 kernel → 1 个融合 kernel

---

## 2. Batch Fusion（批量融合）

### 定义
多个 **shape 相同、参数相似** 的算子可批量执行。

### 2.1 Batch Linear

#### 模式
```python
# 多个独立的 linear 层，shape 相同
y1 = x1 @ W1 + b1  # shape: [batch, hidden]
y2 = x2 @ W2 + b2  # shape: [batch, hidden]
y3 = x3 @ W3 + b3  # shape: [batch, hidden]
# 可批量执行为 batch_linear
```

#### 融合条件
1. **shape 一致**: 所有 linear 的输入/输出 shape 相同
2. **数量足够**: 至少若干个（默认 5）
3. **无复杂依赖**: 各 linear 之间无数据依赖

#### 融合收益
- **提升并行度**: 多个 matmul 合并为单个大 matmul
- **减少 kernel 启动**: N 次 → 1 次

### 2.2 Batch LayerNorm

#### 模式
```python
# 多个独立的 layernorm，参数相同
y1 = F.layer_norm(x1, normalized_shape, weight, bias, eps)
y2 = F.layer_norm(x2, normalized_shape, weight, bias, eps)
y3 = F.layer_norm(x3, normalized_shape, weight, bias, eps)
# 可批量执行
```

#### 融合条件
1. **参数一致**: normalized_shape, weight, bias, eps 相同
2. **shape 兼容**: 输入 shape 可以 stack
3. **数量足够**: 至少若干个

#### 融合收益
- **减少规约开销**: 批量规约比多次独立规约更高效
- **提升缓存命中**: 连续访问提升缓存命中率

---

## 3. Cat + Pointwise 融合

### 定义
`cat` 后紧跟 pointwise 操作时，可将 cat 融合到 pointwise kernel。

### 模式
```python
# 原始代码
tmp = torch.cat([a, b, c], dim=1)
y = torch.relu(tmp)

# 优化建议: cat 融合到 relu kernel
# 直接从 a, b, c 读取并应用 relu，无需材料化 tmp
```

### 融合条件
1. **cat 输入数少**: ≤ 阈值（默认 8）
2. **下游全是 pointwise**: cat 的所有使用者都是 pointwise 操作
3. **输入可融合**: cat 的输入本身是可融合的（如其他 pointwise 结果）
4. **连续访问**: cat 的维度是连续的（Ascend 要求）

### 何时不融合
```python
# 不融合：cat 输入太多
tmp = torch.cat([t1, t2, ..., t20], dim=1)  # 20 个输入，超过阈值
y = torch.relu(tmp)

# 不融合：cat 有多个下游消费者
tmp = torch.cat([a, b], dim=1)
y1 = torch.relu(tmp)
y2 = torch.sigmoid(tmp)  # 多个消费者，应材料化 tmp
```

### 融合收益
- **避免 cat 材料化**: 直接在 pointwise kernel 中处理多个输入
- **减少内存写回**: 省略 tmp 的写回

---

## 注释约定

### Horizontal Fusion
```python
# LLM_HINT_START
# 优化建议: Horizontal Fusion
# 以下 3 个独立操作共享输入 x，可水平融合
# 收益: x 只从内存读取 1 次，减少 2 次 kernel 启动
y1 = x * 2.0
y2 = x + 1.0
y3 = torch.relu(x)
# LLM_HINT_END
```

### Batch Linear
```python
# LLM_HINT_START
# 优化建议: Batch Linear Fusion
# 以下 3 个 linear 层 shape 相同，可批量执行
# 收益: 合并为单个大 matmul，提升并行度
y1 = x1 @ W1 + b1
y2 = x2 @ W2 + b2
y3 = x3 @ W3 + b3
# LLM_HINT_END
```

### Cat + Pointwise
```python
# LLM_HINT_START
# 优化建议: Cat + Pointwise Fusion
# cat 后紧跟 pointwise，可融合避免 tmp 材料化
tmp = torch.cat([a, b, c], dim=1)
y = torch.relu(tmp)
# LLM_HINT_END
```

---

## 参考实现位置
- Ascend CANN 算子库中的融合算子
- TileLang-NPUIR 的 vector/cube API

