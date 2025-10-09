# DSL文档生成任务

---
## 【填写以下信息】

**DSL名称**: `_____`  (例如: tilelang, taichi, mojo)

**目标后端硬件**: `_____`  (例如: CUDA GPU, Ascend NPU, CPU)

**DSL代码仓路径**: `_____`  (例如: /path/to/your_dsl, https://github.com/xxx/your_dsl)

---

## 你的任务

为上述DSL生成符合AIKG规范的完整文档集。

## 第一步：理解AIKG的文档规范

先阅读以下内容，理解AIKG对DSL文档的要求：

### 1. 阅读DDI规范
打开 `aikg/docs/CN/DocDrivenIntegration.md`，了解文档驱动式接入的基本要求。

### 2. 重点学习triton_docs（最重要）
打开 `aikg/python/ai_kernel_generator/resources/docs/triton_docs/`，这是最完整的参考示例：
- 阅读 `basic_docs.md` - 理解基础教程的写法
- 阅读 `api/api.md` - 理解API参考的组织方式
- 阅读 `suggestion_docs.md` - 理解优化建议的内容
- 查看 `examples/` 目录 - 理解示例代码的命名和格式

### 3. 对比其他DSL文档
快速浏览 `cuda_docs/`, `cpu_docs/`, `swft_docs/`，了解不同DSL的文档差异。

### 4. 查看配置使用方式
打开 `aikg/python/ai_kernel_generator/config/` 目录下的配置文件（如 `default_triton_config.yaml`），看看 `docs_dir` 字段如何配置。

## 第二步：探索目标DSL仓库

现在去探索上面填写的DSL代码仓，找到以下关键信息：

### 1. 核心概念和设计目标
- 打开 `README.md` 和主要文档，提取DSL的核心概念
- 找到关键术语（如内核定义方式、执行模型、内存层次等）

### 2. API定义
- 找到主要的API文件（如 `python/xxx/lang.py`, `include/api.h` 等）
- 列出所有导出的API函数
- 记录函数签名、参数、功能说明

### 3. 示例代码
- 在 `examples/`, `tutorials/`, `tests/` 等目录中找示例
- 重点关注：vector_add, matmul, softmax, layer_norm 等典型算子
- 理解示例代码的结构和模式

### 4. 优化建议和最佳实践
- 查找性能优化相关的文档或注释
- 找到常见错误、注意事项、调试技巧

## 第三步：生成AIKG格式的文档

在 `aikg/python/ai_kernel_generator/resources/docs/{dsl_name}_docs/` 目录下创建以下文档：

### 必需：`basic_docs.md`
参考 `triton_docs/basic_docs.md` 的结构，编写包含：
- 核心概念（内核、网格、内存层次等）
- 标准内核结构（5步模式）
- 编程模式（向量操作、归约、矩阵运算）
- 边界处理示例

### 强烈推荐：`api/api.md`
参考 `triton_docs/api/api.md`，按分类整理API：
- 内核装饰器/定义方式
- 内存操作API（load, store等）
- 张量操作API（创建、运算）
- 数学函数API
  
### 强烈推荐：`suggestion_docs.md`
参考 `triton_docs/suggestion_docs.md`，提供：
- 性能优化策略（块大小选择、内存访问优化）
- 数值稳定性技巧
- API使用限制和替代方案
- 常见错误速查表

### 强烈推荐：`examples/` 目录
创建示例代码，文件命名格式：`{framework}_*.py`
- `torch_vector_add.py` - 向量加法
- `torch_matmul.py` - 矩阵乘法
- `torch_softmax.py` - Softmax
- `numpy_*.py` - NumPy版本（如需要）

示例代码必须包含完整的kernel定义和启动函数。

## 第四步：校验文档

生成完成后，运行校验脚本：
```bash
cd aikg/tools/gen_docs
python validate_dsl_docs.py ../../python/ai_kernel_generator/resources/docs/{dsl_name}_docs
```

确保：
- ✅ `basic_docs.md` 存在
- ⚠️  `api/api.md` 存在（强烈推荐）
- ⚠️  `suggestion_docs.md` 存在（强烈推荐）
- ⚠️  `examples/` 目录存在（强烈推荐）

## 质量要求

- 文档结构必须与 `triton_docs` 保持一致
- 代码示例必须可运行且符合命名规范
- 必须涵盖DSL的核心特性和常用模式
- 语言清晰、示例完整

