#!/bin/bash
# daily_micro_refactor.sh - 基于最近commit的微重构脚本，调用Qwen Code CLI进行代码改进

# 基于aikg目录的路径
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
# 不使用日志文件，直接输出到控制台
COMMIT_COUNT=${1:-10}  # 默认检查最近10个commit

echo "🌅 基于最近commit的微重构任务开始"
echo "日期: $(date)"
echo "项目: $PROJECT_ROOT"
echo "检查最近commit数: $COMMIT_COUNT"
echo "========================================"

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 切换到项目目录
cd "$PROJECT_ROOT" || {
    echo "❌ 无法切换到项目目录: $PROJECT_ROOT"
    exit 1
}

# 检查git状态
if ! git rev-parse --git-dir > /dev/null 2>&1; then
    echo "❌ 当前目录不是git仓库"
    exit 1
fi

# 获取最近commit涉及的文件
echo "🔍 查找最近 $COMMIT_COUNT 个commit涉及的文件..."

# 获取最近commit涉及的所有文件
recent_files=$(git log --name-only --pretty=format: -n "$COMMIT_COUNT" | \
    grep -E '\.py$' | \
    sort -u | \
    grep -v '^$')

if [ -z "$recent_files" ]; then
    echo "ℹ️  最近 $COMMIT_COUNT 个commit中没有Python文件"
    exit 0
fi

echo "📋 最近commit涉及的Python文件:"
echo "$recent_files"

# 过滤文件：排除不需要处理的目录
echo ""
echo "🔍 过滤文件（排除test、thirdparty、benchmark等）..."

# 创建临时文件来存储候选文件
TEMP_CANDIDATES="/tmp/candidate_files_$$"
> "$TEMP_CANDIDATES"

echo "$recent_files" | while IFS= read -r file; do
    # 检查文件是否存在
    if [ ! -f "$file" ]; then
        echo "⏭️  文件不存在: $file"
        continue
    fi
    
    # 检查是否在排除目录中
    if echo "$file" | grep -qE "(test|thirdparty|__pycache__|build|dist|\.git|venv|benchmark|bench|examples|docs)"; then
        echo "⏭️  跳过排除文件: $file"
        continue
    fi
    
    # 检查文件是否最近7天内被微重构过
    if git log --oneline -1 --since="7 days ago" -- "$file" | grep -q "refactor.*micro improvements"; then
        echo "⏭️  跳过最近已重构: $file"
        continue
    fi
    
    # 检查文件大小（跳过过大的文件）
    file_size=$(wc -l < "$file" 2>/dev/null || echo "0")
    if [ "$file_size" -gt 1000 ]; then
        echo "⏭️  跳过过大文件 ($file_size 行): $file"
        continue
    fi
    
    # 文件通过所有检查，添加到候选列表
    echo "$file" >> "$TEMP_CANDIDATES"
    echo "✅ 候选文件: $file"
done

# 读取候选文件
candidate_files=$(cat "$TEMP_CANDIDATES" 2>/dev/null || echo "")
rm -f "$TEMP_CANDIDATES"

if [ -z "$candidate_files" ]; then
    echo "ℹ️  没有找到需要处理的文件"
    exit 0
fi

echo ""
echo "🎯 最终候选文件:"
echo "$candidate_files"

# 处理候选文件
count=0
success=0
failed=0

echo "$candidate_files" | while IFS= read -r file; do
    if [ -n "$file" ]; then
        count=$((count + 1))
        echo ""
        echo "📁 [$count] 处理: $(basename "$file")"
        echo "路径: $file"
        
        if "$SCRIPT_DIR/safe_auto_refactor.sh" "$file"; then
            echo "✅ 成功处理: $(basename "$file")"
            success=$((success + 1))
        else
            echo "❌ 处理失败: $(basename "$file")"
            failed=$((failed + 1))
        fi
        
        # 文件间延迟
        echo "⏱️  等待 15 秒..."
        sleep 15
    fi
done

echo ""
echo "========================================"
echo "🌙 基于最近commit的微重构任务完成"
echo "完成时间: $(date)"
echo "📊 处理统计:"
echo "  - 检查的commit数: $COMMIT_COUNT"
echo "  - 处理的文件数: $count"
echo "  - 成功: $success"
echo "  - 失败: $failed"

# 如果有成功的改进，发送通知（可选）
if [ "$success" -gt 0 ]; then
    echo ""
    echo "🎉 成功改进了 $success 个最近修改的文件！"
    
    # 可以在这里添加通知逻辑，比如发送邮件或Slack消息
    # echo "Recent commit micro-refactor completed: $success files improved" | mail -s "Code Quality Update" your@email.com
fi
