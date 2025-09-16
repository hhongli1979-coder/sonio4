#!/bin/bash
# safety_check.sh - 安全检查脚本，验证Qwen Code CLI的改进结果

FILE="$1"
if [ -z "$FILE" ]; then
    echo "Usage: $0 <file_path>"
    exit 1
fi

echo "🔍 开始安全检查: $(basename "$FILE")"

# 1. 语法检查
echo "  检查Python语法..."
if ! python -m py_compile "$FILE" 2>/dev/null; then
    echo "❌ Python语法检查失败"
    return 1
fi
echo "✅ Python语法检查通过"

# 2. 检查变更幅度（防止过度修改）
if git diff --quiet "$FILE"; then
    echo "ℹ️  文件无变更"
    return 0
fi

echo "  检查变更幅度..."
lines_changed=$(git diff --numstat "$FILE" | awk '{print $1+$2}')
total_lines=$(wc -l < "$FILE" 2>/dev/null || echo "0")

if [ "$total_lines" -eq 0 ]; then
    echo "❌ 无法读取文件行数"
    return 1
fi

# 使用bc计算变更比例（如果可用），否则使用简单比较
if command -v bc >/dev/null 2>&1; then
    change_ratio=$(echo "scale=2; $lines_changed / $total_lines" | bc)
    if (( $(echo "$change_ratio > 0.3" | bc -l) )); then
        echo "❌ 变更幅度过大: ${change_ratio} (${lines_changed}/${total_lines})"
        return 1
    fi
    echo "✅ 变更幅度合理: ${change_ratio} (${lines_changed}/${total_lines})"
else
    # 简单的整数比较
    max_changes=$((total_lines * 3 / 10))  # 30%
    if [ "$lines_changed" -gt "$max_changes" ]; then
        echo "❌ 变更幅度过大: ${lines_changed}/${total_lines}"
        return 1
    fi
    echo "✅ 变更幅度合理: ${lines_changed}/${total_lines}"
fi

# 3. 检查是否有相关测试文件
echo "  检查相关测试..."
test_patterns=(
    "$(dirname "$FILE")/test_$(basename "$FILE")"
    "$(dirname "$FILE")/tests/test_$(basename "$FILE")"
    "tests/$(basename "$FILE" .py)_test.py"
    "test/$(basename "$FILE" .py)_test.py"
)

test_found=false
for pattern in "${test_patterns[@]}"; do
    if ls $pattern 2>/dev/null | head -1 >/dev/null; then
        test_file=$(ls $pattern 2>/dev/null | head -1)
        echo "  找到测试文件: $test_file"
        echo "  运行测试..."
        if python -m pytest "$test_file" -v --tb=short 2>/dev/null; then
            echo "✅ 相关测试通过"
        else
            echo "❌ 相关测试失败"
            return 1
        fi
        test_found=true
        break
    fi
done

if [ "$test_found" = false ]; then
    echo "ℹ️  未找到相关测试文件（这是正常的）"
fi

# 4. 检查导入是否正常
echo "  检查导入依赖..."
if python -c "
import sys
import ast
import importlib.util

try:
    with open('$FILE', 'r', encoding='utf-8') as f:
        tree = ast.parse(f.read())
    
    # 检查所有导入
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                try:
                    __import__(alias.name)
                except ImportError as e:
                    print(f'导入错误: {alias.name} - {e}')
                    sys.exit(1)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                try:
                    __import__(node.module)
                except ImportError as e:
                    print(f'导入错误: {node.module} - {e}')
                    sys.exit(1)
    
    print('✅ 所有导入检查通过')
except Exception as e:
    print(f'❌ 导入检查失败: {e}')
    sys.exit(1)
" 2>/dev/null; then
    echo "✅ 导入依赖检查通过"
else
    echo "❌ 导入依赖检查失败"
    return 1
fi

echo "🎉 所有安全检查通过！"
return 0
