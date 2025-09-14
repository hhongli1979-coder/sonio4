#!/bin/bash
# micro_refactor_single.sh - 单文件微重构脚本，调用Qwen Code CLI进行代码改进

FILE_PATH="$1"
if [ -z "$FILE_PATH" ]; then
    echo "Usage: $0 <file_path>"
    echo "Example: $0 python/ai_kernel_generator/core/agent/conductor.py"
    exit 1
fi

if [ ! -f "$FILE_PATH" ]; then
    echo "错误: 文件不存在: $FILE_PATH"
    exit 1
fi

# 构建微重构提示，明确指定要处理的文件
PROMPT="请对文件 $FILENAME 进行微小的代码质量改进，只做以下安全的改进：

1. **整理import语句顺序**：
   - 标准库导入
   - 第三方库导入  
   - 本地模块导入
   - 每组之间用空行分隔

2. **添加缺失的类型注解**（仅在明显且安全的情况下）：
   - 函数参数类型
   - 返回值类型
   - 类属性类型

3. **改进日志格式**：
   - 使用 %s, %d 格式而不是字符串拼接
   - 使用 f-string 替代 % 格式化（Python 3.6+）

4. **修复明显的代码风格问题**：
   - 行尾空格
   - 多余的空行
   - 变量命名规范

5. **添加简单的docstring**（如果明显缺失且容易理解）

**重要要求**：
- 只处理文件 $FILENAME，不要处理其他文件
- 只做微小、安全的改进
- 绝对不要改变任何业务逻辑
- 不要重构复杂的函数结构  
- 保持原有的功能完全不变
- 不要添加新的依赖或导入
- 如果不确定，宁可不改

请直接修改文件 $FILENAME，不需要额外解释。"

echo "正在处理文件: $FILE_PATH"
echo "开始时间: $(date)"

# 切换到文件所在目录
cd "$(dirname "$FILE_PATH")"
FILENAME="$(basename "$FILE_PATH")"

# 创建一个临时目录，只包含要处理的文件
TEMP_DIR="/tmp/qwen_refactor_$$"
mkdir -p "$TEMP_DIR"
cp "$FILENAME" "$TEMP_DIR/"

# 切换到临时目录执行qwen
cd "$TEMP_DIR"

# 执行qwen微重构 - 在只包含目标文件的目录中运行
if qwen --yolo -p "$PROMPT"; then
    # 如果成功，将修改后的文件复制回原位置
    ORIGINAL_DIR="$(dirname "$FILE_PATH")"
    cp "$FILENAME" "$ORIGINAL_DIR/"
    echo "✅ 微重构完成: $FILE_PATH"
    echo "完成时间: $(date)"
    # 清理临时目录
    rm -rf "$TEMP_DIR"
    exit 0
else
    echo "❌ 微重构失败: $FILE_PATH"
    # 清理临时目录
    rm -rf "$TEMP_DIR"
    exit 1
fi
