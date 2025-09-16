# 🔧 AI微重构工具

基于Qwen Code CLI的自动化代码质量改进工具，通过AI持续优化代码质量。

## 🚀 快速开始

```bash
# 测试环境
aikg/tools/ai_refactor/ai_refactor.sh test

# 处理单个文件
aikg/tools/ai_refactor/ai_refactor.sh single python/ai_kernel_generator/core/agent/conductor.py

# 基于最近commit重构（推荐）
aikg/tools/ai_refactor/ai_refactor.sh daily 10
```

## 📋 命令说明

| 命令 | 功能 | 示例 |
|------|------|------|
| `test` | 检查环境和依赖 | `aikg/tools/ai_refactor/ai_refactor.sh test` |
| `single <file>` | 处理单个文件 | `aikg/tools/ai_refactor/ai_refactor.sh single python/ai_kernel_generator/core/agent/conductor.py` |
| `daily [count]` | 基于最近commit重构 | `aikg/tools/ai_refactor/ai_refactor.sh daily 10` |
| `config` | 显示配置信息 | `aikg/tools/ai_refactor/ai_refactor.sh config` |

## 🎯 改进内容

- ✅ 整理import语句顺序
- ✅ 添加类型注解
- ✅ 改进日志格式
- ✅ 修复代码风格问题
- ✅ 添加简单docstring

## ⚙️ 配置

编辑 `config.yaml` 调整：
- 排除目录（默认排除benchmark、test等）
- 文件大小限制
- 变更幅度限制

## 🛡️ 安全保障

- 自动语法检查
- 变更幅度限制（<30%）
- 失败自动回滚
- Git提交记录

## 📊 查看结果

```bash
# 查看最近改进
git log --oneline --grep="micro improvements" -5

# 查看具体改动
git show HEAD
```

## 📝 使用提示

- 所有命令都可以在项目根目录直接运行
- 文件路径相对于 `aikg/` 目录
- 工具会自动计算正确的路径