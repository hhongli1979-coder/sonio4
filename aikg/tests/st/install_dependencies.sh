#!/bin/bash

# AIKG CPU torchcpp 依赖安装脚本
# 这个脚本帮助安装运行 CPU torchcpp 测试所需的依赖

echo "=== AIKG CPU torchcpp 依赖安装脚本 ==="
echo ""

# 检测操作系统
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    OS="linux"
elif [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macos"
else
    echo "不支持的操作系统: $OSTYPE"
    exit 1
fi

echo "检测到操作系统: $OS"
echo ""

# 检查 Python 环境
echo "检查 Python 环境..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo "错误: 找不到 Python 解释器"
    exit 1
fi

echo "Python 命令: $PYTHON_CMD"
echo ""

# 检查 conda 环境
if command -v conda &> /dev/null; then
    echo "检测到 conda 环境"
    USE_CONDA=true
else
    echo "未检测到 conda 环境，将使用 pip"
    USE_CONDA=false
fi
echo ""

# 安装 Ninja
echo "安装 Ninja 构建系统..."
if [ "$USE_CONDA" = true ]; then
    conda install -y ninja
else
    pip install ninja
fi

if [ $? -eq 0 ]; then
    echo "✓ Ninja 安装成功"
else
    echo "✗ Ninja 安装失败"
    echo "请手动安装: pip install ninja"
fi
echo ""

# 检查 C++ 编译器
echo "检查 C++ 编译器..."
if command -v gcc &> /dev/null; then
    echo "✓ 找到 GCC: $(gcc --version | head -n1)"
elif command -v clang &> /dev/null; then
    echo "✓ 找到 Clang: $(clang --version | head -n1)"
else
    echo "✗ 未找到 C++ 编译器"
    if [ "$OS" = "macos" ]; then
        echo "在 macOS 上，请运行: xcode-select --install"
    elif [ "$OS" = "linux" ]; then
        echo "在 Linux 上，请安装: sudo apt-get install build-essential (Ubuntu/Debian)"
        echo "或: sudo yum groupinstall 'Development Tools' (CentOS/RHEL)"
    fi
fi
echo ""

# 检查 Python 开发头文件
echo "检查 Python 开发环境..."
$PYTHON_CMD -c "import distutils.sysconfig; print('✓ Python 开发环境正常')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "✗ Python 开发环境可能有问题"
    if [ "$OS" = "linux" ]; then
        echo "请安装: sudo apt-get install python3-dev (Ubuntu/Debian)"
        echo "或: sudo yum install python3-devel (CentOS/RHEL)"
    fi
fi
echo ""

# 检查 PyTorch
echo "检查 PyTorch..."
$PYTHON_CMD -c "import torch; print(f'✓ PyTorch 版本: {torch.__version__}')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "✗ PyTorch 未安装或有问题"
    echo "请安装 PyTorch: https://pytorch.org/get-started/locally/"
fi
echo ""

# 测试 C++ 扩展编译
echo "测试 C++ 扩展编译..."
$PYTHON_CMD -c "
import torch
from torch.utils.cpp_extension import load_inline
try:
    ext = load_inline(
        name='test_compile',
        cpp_sources=['#include <torch/extension.h>'],
        verbose=False
    )
    print('✓ C++ 扩展编译测试通过')
except Exception as e:
    print(f'✗ C++ 扩展编译测试失败: {e}')
" 2>/dev/null

echo ""
echo "=== 依赖检查完成 ==="
echo ""
echo "如果所有检查都通过，你现在可以运行测试:"
echo "python tests/st/test_torchcpp_extension.py"
echo ""
echo "如果遇到问题，请参考 README_cpu_torchcpp.md 中的故障排除部分"
