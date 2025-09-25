# CPU torchcpp 测试说明

## 概述
本测试验证 AIKG 的 CPU 后端支持，使用 PyTorch C++ Extension 实现算子。

**注意**: 本测试在 Linux 环境下开发和测试，推荐在 Linux 环境中运行。

## 测试文件
- `test_kernel_verifier_cpu_torchcpp.py`: 完整的 AIKG 验证和性能测试
- `test_torchcpp_extension.py`: 独立的 C++ 扩展测试脚本
- `relu_torchcpp.cpp`: C++ 实现的 ReLU 算子

## 快速开始

### 1. 自动安装依赖
我们提供了一个自动化的依赖安装脚本：

```bash
# 在 aikg 目录下运行
chmod +x tests/st/install_dependencies.sh
./tests/st/install_dependencies.sh
```

这个脚本会自动：
- 检测操作系统和 Python 环境
- 安装 Ninja 构建系统
- 检查 C++ 编译器和 Python 开发环境
- 验证 PyTorch 安装
- 测试 C++ 扩展编译功能

### 2. 手动安装依赖
如果你更喜欢手动安装，请参考下面的详细说明。

## 依赖要求

### 系统依赖 (Linux)
- C++ 编译器 (gcc/g++ >= 7.0 或 clang >= 5.0)
- Python 开发头文件
- 足够的内存用于编译

### Python 依赖
- PyTorch >= 1.9.0
- 其他 AIKG 依赖

### 构建工具依赖
- **推荐**: Ninja 构建系统 (`conda install ninja` 或 `pip install ninja`)
- **备选**: 完整的 setuptools 环境（会自动回退使用）

## 编译选项

### 使用 Ninja (推荐)
```bash
# 安装 Ninja
conda install ninja
# 或
pip install ninja

# 然后运行测试
python tests/st/test_torchcpp_extension.py
```

### 使用 setuptools (备选)
如果 Ninja 不可用，系统会自动回退到 setuptools 编译。

## 注意事项
- 首次运行时会编译 C++ 扩展，可能需要几分钟
- 编译后的扩展会缓存在 `~/.cache/torch_extensions/` 目录
- 确保系统有足够的内存进行编译
- 如果 C++ 扩展测试失败，请检查编译环境和依赖
- **重要**: 推荐在 Linux 环境中运行，避免 macOS 的 C++ 标准库路径问题

## 运行测试

### 1. 独立测试 C++ 扩展
首先运行这个脚本来验证 C++ 扩展是否能正确编译和运行：
```bash
cd aikg
python tests/st/test_torchcpp_extension.py
```

### 2. 基本验证测试
```bash
# 解决可能的libstdc++版本冲突问题
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python -m pytest tests/st/test_kernel_verifier_cpu_torchcpp.py::test_kernel_verifier_cpu_torchcpp -v
```

### 3. 性能分析测试
```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python -m pytest tests/st/test_kernel_verifier_cpu_torchcpp.py::test_kernel_verifier_profiling_cpu_torchcpp -v
```

### 4. 运行所有 CPU torchcpp 测试
```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python -m pytest tests/st/test_kernel_verifier_cpu_torchcpp.py -v
```

## 解决libstdc++版本冲突

在某些环境中，可能会遇到libstdc++版本冲突的问题，表现为如下错误：
- `version 'CXXABI_1.3.15' not found`
- `version 'GLIBCXX_3.4.32' not found`

这是由于PyTorch编译时使用的libstdc++版本与系统中numpy链接的版本不一致导致的。可以通过设置`LD_PRELOAD`环境变量来解决：

```bash
# 临时设置环境变量
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6

# 或者在运行命令时直接设置
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python -m pytest tests/st/test_kernel_verifier_cpu_torchcpp.py -v
```

## 测试流程

### C++ 扩展测试 (`test_torchcpp_extension.py`)
1. 编译 C++ 扩展
2. 验证函数导出
3. 测试 float32 和 float16 数据类型
4. 验证输出结果正确性

### AIKG 验证测试
1. **验证阶段**: 
   - 生成验证项目（包含 C++ 源文件和 Python 包装文件）
   - 使用 `torch.utils.cpp_extension.load` 编译 C++ 扩展
   - 比较 PyTorch 原生实现和 C++ 扩展的结果

2. **性能分析阶段**:
   - 分别测量 PyTorch 原生实现和 C++ 扩展的执行时间
   - 生成 JSON 格式的性能结果文件
   - 计算加速比
