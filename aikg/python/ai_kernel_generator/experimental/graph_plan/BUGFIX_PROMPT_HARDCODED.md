# Bug 修复：Prompt 模板中硬编码的融合策略

## 🐛 问题描述

**症状**: 在 YAML 配置中禁用了 `matmul_epilogue` 策略后，LLM 仍然会生成 matmul 融合的优化建议。

**原因**: Prompt 模板中硬编码了"常见融合模式"示例，包含 matmul + epilogue，导致即使策略文档中不包含该策略，LLM 仍然会考虑这种融合。

## 🔍 问题定位

### 代码流程

1. **配置加载** (`graph_plan_agent.py` L118-123):
   ```python
   strategies = load_strategies(
       backend=self.backend,
       arch=self.arch,
       framework=self.framework,
       config=self.config,
   )
   ```
   ✅ 正确：只加载 `enabled_strategies` 中列出的策略

2. **策略注入** (`graph_plan_agent.py` L126-129):
   ```python
   all_strategies_text = "\n\n".join([
       f"### 策略: {name}\n{content}" 
       for name, content in strategies.items()
   ]) if strategies else "无可用策略文档"
   ```
   ✅ 正确：只注入已加载的策略文档

3. **Prompt 模板问题** (`graph_plan_split.j2` L37-43):
   ```jinja2
   3. **融合策略**：
      - 根据策略文档识别可融合的算子组
      - 常见融合模式：
        * Elementwise 融合（mul, add, sigmoid, relu等）
        * Matmul + Epilogue（matmul + relu/add等）  ← ❌ 硬编码！
        * Reduction 融合（sum, mean等）
   ```
   ❌ 问题：硬编码了融合模式示例

4. **示例代码问题** (`graph_plan_split.j2` L66-79):
   ```python
   # PART[2]: LLM_HINT_START
   # kernel_name: aikg_fused_part_2
   # matmul 和 relu 融合为 epilogue  ← ❌ 硬编码的 matmul 融合示例！
   t5 = torch.matmul(t3, weight)
   t6 = torch.relu(t5)
   # PART[2]: LLM_HINT_END
   ```
   ❌ 问题：示例中包含 matmul epilogue 融合

## ✅ 修复方案

### 1. 移除硬编码的融合模式列表

**修改前** (`graph_plan_split.j2`):
```jinja2
3. **融合策略**：
   - 根据策略文档识别可融合的算子组
   - 常见融合模式：
     * Elementwise 融合（mul, add, sigmoid, relu等）
     * Matmul + Epilogue（matmul + relu/add等）
     * Reduction 融合（sum, mean等）
   - 每个 PART 应该是一个合理的融合单元
```

**修改后**:
```jinja2
3. **融合策略**：
   - **严格根据上述策略文档**识别可融合的算子组
   - 只考虑策略文档中明确提到的融合模式
   - 不要基于通用知识添加策略文档中未提及的融合
   - 每个 PART 应该是一个合理的融合单元
```

### 2. 更新示例代码

**修改前**: 示例包含 matmul + relu 融合

**修改后**: 示例更通用，移除 matmul 相关内容，并添加明确说明：
```python
# PART[1]: LLM_HINT_START
# kernel_name: aikg_fused_part_1
# 融合策略：根据策略文档确定
# （此处仅为格式示例，实际融合内容依赖策略文档）
t1 = x * 2.0
t2 = t1 + bias
t3 = torch.sigmoid(t2)
# PART[1]: LLM_HINT_END
```

并在示例后添加：
```
**重要**: 上述示例仅展示 PART 标记的格式，具体融合哪些算子必须严格遵循策略文档。
```

### 3. 加强策略遵循约束

在 `graph_plan.j2` 中更新规则：

**修改前**:
```
3. **遵循策略**: 优先考虑策略文档中描述的优化方式（如 elementwise 融合）
```

**修改后**:
```
3. **严格遵循策略**: **只考虑策略文档中明确提到的优化方式**，不要基于通用知识添加策略文档中未提及的融合
```

## 📋 修改的文件

1. ✅ `resources/prompts/graph_plan/graph_plan_split.j2`
   - 移除硬编码的融合模式列表
   - 更新示例代码，移除 matmul 示例
   - 添加明确的约束说明

2. ✅ `resources/prompts/graph_plan/graph_plan.j2`
   - 加强策略遵循约束
   - 更新示例说明

## 🎯 效果验证

修复后，当在配置中禁用 `matmul_epilogue` 时：

### 配置文件 (`graph_plan_config_ascend.yaml`):
```yaml
graph_plan:
  enabled_strategies: [
    "elemwise_fusion",
    "reduction_fusion",
    # "matmul_epilogue",  # ← 禁用
    "horizontal_batch_fusion",
    "permute_optimization",
    "loop_fusion"
  ]
```

### 预期行为：
1. ✅ `load_strategies()` 不会加载 `matmul_epilogue.md`
2. ✅ `strategy_doc` 不包含 matmul epilogue 相关内容
3. ✅ Prompt 模板不再包含硬编码的 matmul 融合示例
4. ✅ LLM 不会生成 matmul 融合的优化建议

## 📝 注意事项

1. **LLM 可能仍基于通用知识推理** - 虽然我们加强了约束，但 LLM 可能仍然会基于其训练知识做出推理。如果仍然出现问题，可能需要在 prompt 中更强调：
   ```
   ⚠️ 警告：严禁使用策略文档之外的优化知识！如果策略文档中没有提到某种融合，绝对不要建议该融合！
   ```

2. **配置验证** - 可以添加日志输出，确认策略加载情况：
   ```python
   logger.info(f"已加载的策略: {list(strategies.keys())}")
   logger.info(f"策略文档长度: {len(all_strategies_text)} 字符")
   ```

3. **Prompt 可见性** - 可以考虑在测试时输出完整的 formatted_prompt，确认 LLM 收到的 prompt 不包含禁用的策略。

## 🔄 未来改进

1. **动态示例** - 可以考虑根据加载的策略动态生成示例代码
2. **策略验证** - 在 LLM 输出后，验证生成的融合建议是否都在启用的策略列表中
3. **分层 Prompt** - 将硬约束和软建议分层，确保硬约束优先级更高

## 相关文件

- `aikg/python/ai_kernel_generator/experimental/graph_plan/strategies/registry.py` - 策略加载
- `aikg/python/ai_kernel_generator/experimental/graph_plan/graph_plan_agent.py` - Agent 实现
- `aikg/python/ai_kernel_generator/resources/prompts/graph_plan/*.j2` - Prompt 模板
- `aikg/python/ai_kernel_generator/experimental/graph_plan/STRATEGY_CONTROL.md` - 策略控制文档

