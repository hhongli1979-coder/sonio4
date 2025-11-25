# DSL文档生成工具

## 这个工具是做什么的

为AIKG生成新DSL的标准文档，让LLM agent自动完成文档接入工作。

## 目录文件

- **`DSL_DOCS_GENERATION_TASK.md`** - 任务文档（给LLM agent执行）
- **`validate_dsl_docs.py`** - 校验脚本（检查生成的文档结构）

## 怎么使用

### 第1步：填写DSL信息

打开 `DSL_DOCS_GENERATION_TASK.md`，在开头填写3个信息：

```markdown
**DSL名称**: tilelang
**目标后端硬件**: CUDA GPU
**DSL代码仓路径**: /path/to/tilelang
```

### 第2步：让LLM agent执行任务

把 `DSL_DOCS_GENERATION_TASK.md` 给你的LLM agent（Claude、Cursor等）读。

它会按照文档指引：
1. 学习AIKG的文档规范（triton_docs）
2. **系统化发现和列举 DSL 的所有 API**
3. 生成符合格式的文档（**要求 API 覆盖率 ≥ 80%**）
4. **自我验证**：检查是否遗漏关键 API

### 第3步：校验结果

```bash
cd aikg/tools/gen_docs
python validate_dsl_docs.py ../../python/ai_kernel_generator/resources/docs/{dsl_name}_docs
```

检查：
- ✅ `basic_docs.md` 是否存在（必需）
- ⚠️  `api/api.md` 是否存在（推荐）
- ⚠️  `suggestion_docs.md` 是否存在（推荐）
- ⚠️  `examples/` 是否存在（推荐）

### 第4步：在AIKG中使用

打开 `aikg/python/ai_kernel_generator/config/your_config.yaml`，添加：

```yaml
docs_dir:
  designer: "resources/docs/{dsl_name}_docs"
  coder: "resources/docs/{dsl_name}_docs"
```

## 完整示例（以tilelang为例）

```bash
cd aikg/tools/gen_docs

# 1. 填写任务信息
vim DSL_DOCS_GENERATION_TASK.md
# 填写 DSL 名称、硬件、路径

# 2. 给 LLM 读任务文档
# LLM 会：
#   - 发现和列举所有 API
#   - 生成文档（覆盖率 ≥ 80%）
#   - 自我验证是否有遗漏

# 3. 校验结构
python validate_dsl_docs.py ../../python/ai_kernel_generator/resources/docs/tilelang_docs

# 4. 配置使用
# 编辑 config/your_config.yaml，加上 docs_dir 配置
```

## 核心改进

相比之前的版本，新增了关于 **API 发现和覆盖率验证** 的详细指引：

### API 发现方法
- **Python DSL**：从 `__init__.py` 入口追溯
- **C++ DSL**：查找 `include/` 头文件
- **示例反推**：从典型示例中提取使用的 API

### API 文档要求
- **覆盖率目标**：≥ 80% 的公开 API
- **核心 API 必须 100% 覆盖**（装饰器、内存、传输、计算）
- **分层描述**：核心详细、常用简洁、其他列举

### 自我验证方法
- 对照清单统计覆盖率
- 检查关键 API 是否遗漏
- 验证 API 名称拼写

## 注意事项

- 文档必须放在 `aikg/python/ai_kernel_generator/resources/docs/` 下
- 目录命名格式：`{dsl_name}_docs`（如 `triton_docs`）
- 示例代码命名格式：`{framework}_*.py`（如 `torch_vector_add.py`）
- **API 覆盖率要求：≥ 80%**
- 参考 `triton_docs` 是最完整的示例
