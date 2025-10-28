# 禁用策略示例与验证

## ✅ 完整的解决方案

现在系统会在 Prompt 中**显式列出启用和禁用的策略**，强制 LLM 遵守配置。

---

## 🔧 实现机制

### 1. 策略列表生成 (`graph_plan_agent.py`)

系统会自动：
1. 读取配置中 `enabled_strategies` 列出的策略
2. 扫描 `strategies/{arch}/` 目录，找出所有可用策略
3. 计算差集，得到禁用的策略列表
4. 将两个列表传递给 Prompt

```python
# 启用的策略（从配置加载的）
enabled_strategies_list = ["elemwise_fusion", "reduction_fusion", ...]

# 所有可用策略（从目录扫描）
all_available_strategies = ["elemwise_fusion", "matmul_epilogue", ...]

# 禁用的策略（差集）
disabled_strategies_list = ["matmul_epilogue", "epilogue_fusion", ...]
```

### 2. Prompt 显示 (`graph_plan_split.j2` 和 `graph_plan.j2`)

在优化策略文档之前，会显示：

```
## 策略配置状态

⚠️ 重要：请严格遵守以下策略配置！

✅ 启用的策略（仅限以下策略）：
elemwise_fusion, reduction_fusion, horizontal_batch_fusion, permute_optimization, loop_fusion

❌ 禁用的策略（严禁使用）：
matmul_epilogue, epilogue_fusion

规则：
- 只能使用"启用的策略"中列出的优化方式
- 绝对不能使用"禁用的策略"中的任何优化方式
- 如果代码中存在禁用策略相关的算子组合，保持原样，不要添加融合标记
```

---

## 📋 使用示例

### 示例 1: 禁用 matmul 相关融合

**配置文件** (`graph_plan_config_ascend.yaml`):
```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion",
    "reduction_fusion",
    # "matmul_epilogue",  # ← 禁用 matmul 融合
    # "epilogue_fusion",  # ← 已废弃（与 matmul_epilogue 重叠）
    "horizontal_batch_fusion",
    "permute_optimization",
    "loop_fusion"
  ]
```

**注意**：`epilogue_fusion` 已从默认配置中移除，因为其功能与 `matmul_epilogue` 重叠。

**运行日志**:
```
=== 阶段1：生成带PART标记的融合代码（code0） ===
启用的策略: elemwise_fusion, reduction_fusion, horizontal_batch_fusion, permute_optimization, loop_fusion
禁用的策略: matmul_epilogue
```

**LLM 会看到的 Prompt**:
```
✅ 启用的策略（仅限以下策略）：
elemwise_fusion, reduction_fusion, horizontal_batch_fusion, permute_optimization, loop_fusion

❌ 禁用的策略（严禁使用）：
matmul_epilogue
```

**预期行为**:
- ✅ 会融合 elementwise 操作（mul, add, relu 等）
- ✅ 会融合 reduction 操作（sum, mean 等）
- ❌ **不会**融合 matmul + epilogue
- ❌ **不会**建议 matmul 后接 relu/bias 的融合

**测试代码示例**:
```python
# 以下代码中，matmul + relu 应该保持原样，不融合
def forward(self, x, weight, bias):
    y = torch.matmul(x, weight)  # 不会融合
    z = torch.relu(y)             # 不会融合
    return z
```

### 示例 2: 只启用基础优化

**配置**:
```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion"  # 只启用 elementwise 融合
  ]
```

**LLM 会看到**:
```
✅ 启用的策略（仅限以下策略）：
elemwise_fusion

❌ 禁用的策略（严禁使用）：
reduction_fusion, epilogue_fusion, matmul_epilogue, horizontal_batch_fusion, permute_optimization, loop_fusion
```

**预期行为**:
- ✅ 只会融合 elementwise 操作
- ❌ 不会融合任何其他类型的操作

---

## 🔍 验证方法

### 1. 查看日志

运行测试时，检查日志输出：
```bash
python test_graph_plan.py --backend ascend --case 1
```

查找日志中的策略列表：
```
启用的策略: ...
禁用的策略: ...
```

### 2. 检查生成的代码

查看 LLM 生成的优化代码中：
- 不应该出现禁用策略相关的融合标记
- 只应该出现启用策略相关的优化建议

### 3. 查看完整 Prompt（调试用）

如果需要确认 LLM 收到的完整 prompt，可以在 `graph_plan_agent.py` 中添加：

```python
# 在 run_llm 调用后
logger.debug(f"完整 Prompt:\n{formatted_prompt}")
```

---

## 💡 高级用法

### 临时禁用单个策略

如果你想快速测试禁用某个策略的效果：

```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion",
    "reduction_fusion",
    # "matmul_epilogue",  # ← 临时注释掉
    "epilogue_fusion",
    "horizontal_batch_fusion",
    "permute_optimization",
    "loop_fusion"
  ]
```

### 创建不同的配置文件

针对不同的实验场景：

```bash
# 最小配置（只有 elementwise）
graph_plan_config_minimal.yaml

# 无 matmul 配置（禁用所有 matmul 相关）
graph_plan_config_no_matmul.yaml

# 完整配置（启用所有策略）
graph_plan_config_full.yaml
```

---

## 🐛 如果仍然出现问题

如果 LLM 仍然生成禁用策略的融合，可能的原因：

### 1. LLM 基于通用知识推理

即使明确禁止，LLM 可能仍基于其训练知识做出推理。

**解决方案**: 在 prompt 中添加更强的约束：
```jinja2
**⚠️ 严重警告：**
如果你建议了禁用策略中的任何优化，该建议将被完全忽略并导致测试失败！
```

### 2. 策略文档不够详细

启用的策略文档中可能暗示了其他融合方式。

**解决方案**: 检查策略文档内容，确保没有交叉引用禁用的策略。

### 3. 示例代码的影响

即使我们已经更新了示例，仍可能有残留影响。

**解决方案**: 考虑完全移除示例代码，或使用与启用策略完全匹配的示例。

---

## 📊 效果对比

### 修复前：
```
配置: enabled_strategies = ["elemwise_fusion"]
结果: LLM 仍然生成 matmul + relu 融合 ❌
原因: Prompt 中硬编码了 matmul 示例
```

### 修复后：
```
配置: enabled_strategies = ["elemwise_fusion"]
Prompt 显示:
  ✅ 启用: elemwise_fusion
  ❌ 禁用: matmul_epilogue, epilogue_fusion, ...
结果: LLM 不再生成 matmul 融合 ✅
```

---

## 📝 相关文件

1. **`graph_plan_agent.py`** - 生成策略列表并传递给 prompt
2. **`graph_plan_split.j2`** - 显示启用/禁用策略（split 模式）
3. **`graph_plan.j2`** - 显示启用/禁用策略（普通模式）
4. **`strategies/registry.py`** - 加载并过滤策略
5. **`graph_plan_config_ascend.yaml`** - 配置启用的策略

---

## ✅ 总结

现在系统会：
1. ✅ 自动计算启用和禁用的策略列表
2. ✅ 在 Prompt 中**显式**列出两个列表
3. ✅ 多次强调禁用策略不能使用
4. ✅ 提供清晰的日志输出

这应该能有效防止 LLM 使用禁用的策略！

