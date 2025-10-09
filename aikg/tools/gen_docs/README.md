# DSL文档生成工具

## 这个工具是做什么的

为AIKG生成新DSL的标准文档，让LLM agent自动完成文档接入工作。

## 目录文件

- **`DSL_DOCS_GENERATION_TASK.md`** - 任务文档（给LLM agent执行）
- **`validate_dsl_docs.py`** - 校验脚本（检查生成的文档）

## 怎么使用

### 第1步：填写DSL信息

打开 `DSL_DOCS_GENERATION_TASK.md`，在开头填写3个信息：

```markdown
**DSL名称**: `你的DSL名`
**目标后端硬件**: `目标硬件`
**DSL代码仓路径**: `DSL仓库路径`
```

### 第2步：让LLM agent执行任务

把 `DSL_DOCS_GENERATION_TASK.md` 给你的LLM agent（Qwen Code、Claude、Cursor等）读。

它会自己：
- 看AIKG现有的triton_docs理解规范
- 探索你填的DSL代码仓
- 找到API、示例、文档
- 生成符合AIKG格式的文档

### 第3步：校验结果

```bash
# 检查生成的文档是否完整
python validate_dsl_docs.py ../../python/ai_kernel_generator/resources/docs/{dsl_name}_docs
```

会检查：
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

# 1. 打开任务文档，填信息
vim DSL_DOCS_GENERATION_TASK.md
# 以tilelang为例，填上：
#   DSL名称: tilelang
#   目标后端硬件: CUDA GPU  
#   DSL代码仓路径: /path/to/tilelang

# 2. 给LLM agent读这个文档
cat DSL_DOCS_GENERATION_TASK.md
# LLM会自己去探索仓库并生成文档

# 3. 检查生成结果
python validate_dsl_docs.py ../../python/ai_kernel_generator/resources/docs/tilelang_docs

# 4. 配置AIKG使用生成的文档
# 编辑 config/your_config.yaml，加上docs_dir配置
```

## 注意

- 文档必须放在 `aikg/python/ai_kernel_generator/resources/docs/` 下
- 目录命名格式：`{dsl_name}_docs`（如 `triton_docs`）
- 示例代码命名格式：`{framework}_*.py`（如 `torch_vector_add.py`）
- 参考 `triton_docs` 是最完整的示例
