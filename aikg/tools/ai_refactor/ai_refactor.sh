#!/bin/bash
# ai_refactor.sh - AI微重构工具主入口

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="$SCRIPT_DIR/config.yaml"

# 显示帮助信息
show_help() {
    echo "🔧 AI微重构工具 - 基于Qwen Code CLI的自动化代码质量改进"
    echo ""
    echo "用法: $0 [命令] [选项]"
    echo ""
    echo "命令:"
    echo "  single <file>              处理单个文件"
    echo "  batch [count]              批量处理文件（默认10个）"
    echo "  daily [count]              基于最近commit的微重构（默认10个commit）"
    echo "  test                       测试环境"
    echo "  config                     显示配置信息"
    echo ""
    echo "选项:"
    echo "  -h, --help                 显示此帮助信息"
    echo "  -v, --version              显示版本信息"
    echo ""
    echo "示例:"
    echo "  aikg/tools/ai_refactor/ai_refactor.sh single python/ai_kernel_generator/core/agent/conductor.py"
    echo "  aikg/tools/ai_refactor/ai_refactor.sh daily 15"
    echo "  aikg/tools/ai_refactor/ai_refactor.sh test"
    echo ""
    echo "配置文件: $CONFIG_FILE"
}

# 显示版本信息
show_version() {
    echo "AI微重构工具 v1.0.0"
    echo "基于Qwen Code CLI的自动化代码质量改进工具"
}

# 显示配置信息
show_config() {
    if [ -f "$CONFIG_FILE" ]; then
        echo "📋 当前配置:"
        echo "配置文件: $CONFIG_FILE"
        echo ""
        cat "$CONFIG_FILE"
    else
        echo "❌ 配置文件不存在: $CONFIG_FILE"
        exit 1
    fi
}

# 检查依赖
check_dependencies() {
    local missing_deps=()
    
    if ! command -v qwen >/dev/null 2>&1; then
        missing_deps+=("qwen")
    fi
    
    if ! command -v git >/dev/null 2>&1; then
        missing_deps+=("git")
    fi
    
    if ! command -v python >/dev/null 2>&1; then
        missing_deps+=("python")
    fi
    
    if [ ${#missing_deps[@]} -gt 0 ]; then
        echo "❌ 缺少依赖: ${missing_deps[*]}"
        echo "请安装缺少的依赖后重试"
        exit 1
    fi
}

# 主函数
main() {
    case "${1:-}" in
        "single")
            if [ -z "${2:-}" ]; then
                echo "❌ 请指定要处理的文件"
                echo "用法: $0 single <file_path>"
                exit 1
            fi
            check_dependencies
            "$SCRIPT_DIR/micro_refactor_single.sh" "$2"
            ;;
        "batch")
            check_dependencies
            "$SCRIPT_DIR/batch_micro_refactor.sh" "${2:-10}"
            ;;
        "daily")
            check_dependencies
            "$SCRIPT_DIR/daily_micro_refactor.sh" "${2:-10}"
            ;;
        "test")
            # 集成测试功能
            echo "🧪 AI微重构工具测试"
            echo "=================="
            
            # 检查依赖
            echo "1. 检查依赖..."
            missing_deps=()
            
            if ! command -v qwen >/dev/null 2>&1; then
                missing_deps+=("qwen")
            fi
            
            if ! command -v git >/dev/null 2>&1; then
                missing_deps+=("git")
            fi
            
            if ! command -v python >/dev/null 2>&1; then
                missing_deps+=("python")
            fi
            
            if [ ${#missing_deps[@]} -gt 0 ]; then
                echo "❌ 缺少依赖: ${missing_deps[*]}"
                exit 1
            fi
            
            echo "✅ qwen: $(qwen --version 2>/dev/null || echo '已安装')"
            echo "✅ git: $(git --version 2>/dev/null || echo '已安装')"
            echo "✅ python: $(python --version 2>/dev/null || echo '已安装')"
            
            # 检查git仓库
            if git rev-parse --git-dir > /dev/null 2>&1; then
                echo "✅ 当前目录是git仓库"
            else
                echo "❌ 当前目录不是git仓库"
                exit 1
            fi
            
            # 查找测试文件
            echo ""
            echo "2. 查找测试文件..."
            # 基于aikg目录查找测试文件
            AIKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
            test_file=$(find "$AIKG_ROOT" -name "*.py" -not -path "*/test*" -not -path "*/thirdparty/*" -not -path "*/benchmark/*" -not -path "*/bench/*" -size -10k | head -1)
            
            if [ -n "$test_file" ]; then
                echo "✅ 找到测试文件: $test_file"
                echo "   文件大小: $(wc -l < "$test_file") 行"
            else
                echo "❌ 未找到合适的测试文件"
                exit 1
            fi
            
            echo ""
            echo "🎉 环境检查完成！"
            echo ""
            echo "📋 下一步建议："
            echo "1. 测试单个文件："
            echo "   aikg/tools/ai_refactor/ai_refactor.sh single $test_file"
            echo ""
            echo "2. 基于最近commit重构："
            echo "   aikg/tools/ai_refactor/ai_refactor.sh daily 5"
            ;;
        "config")
            show_config
            ;;
        "-h"|"--help"|"help")
            show_help
            ;;
        "-v"|"--version"|"version")
            show_version
            ;;
        "")
            echo "❌ 请指定命令"
            echo ""
            show_help
            exit 1
            ;;
        *)
            echo "❌ 未知命令: $1"
            echo ""
            show_help
            exit 1
            ;;
    esac
}

# 运行主函数
main "$@"
