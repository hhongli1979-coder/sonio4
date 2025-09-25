# Linux 环境设置指南

## 概述
本指南说明如何在 Linux 环境下设置和运行 AIKG 的 CPU torchcpp 后端。

## 环境要求

### 系统要求
- Linux 发行版 (Ubuntu 18.04+, CentOS 7+, RHEL 7+)
- Python 3.8+
- C++ 编译器 (gcc/g++ >= 7.0 或 clang >= 5.0)

### 依赖安装

#### Ubuntu/Debian
```bash
sudo apt-get update
sudo apt-get install -y build-essential python3-dev python3-pip
```

#### CentOS/RHEL
```bash
sudo yum groupinstall -y "Development Tools"
sudo yum install -y python3-devel python3-pip
```

#### 安装 Python 依赖
```bash
pip install torch ninja
```

## 快速开始

### 1. 克隆和设置
```bash
git clone <your-repo-url>
cd akg/aikg
source env.sh
```

### 2. 运行依赖检查
```bash
chmod +x tests/st/install_dependencies.sh
./tests/st/install_dependencies.sh
```

### 3. 测试 C++ 扩展
```bash
python tests/st/test_torchcpp_extension.py
```

### 4. 运行完整测试
```bash
python -m pytest tests/st/test_kernel_verifier_cpu_torchcpp.py -v
```

## 故障排除

### 常见问题

1. **编译器版本过低**
   ```bash
   gcc --version
   # 确保版本 >= 7.0
   ```

2. **Python 开发头文件缺失**
   ```bash
   # Ubuntu/Debian
   sudo apt-get install python3-dev
   
   # CentOS/RHEL
   sudo yum install python3-devel
   ```

3. **Ninja 未安装**
   ```bash
   pip install ninja
   # 或
   conda install ninja
   ```

4. **权限问题**
   ```bash
   chmod +x tests/st/install_dependencies.sh
   ```

### 调试技巧

1. **检查编译环境**
   ```bash
   python -c "import distutils.sysconfig; print(distutils.sysconfig.get_config_h_filename())"
   ```

2. **清理编译缓存**
   ```bash
   rm -rf ~/.cache/torch_extensions/
   ```

3. **启用详细编译信息**
   ```python
   # 在测试脚本中设置 verbose=True
   ext_module = load_ext(..., verbose=True)
   ```

## 预期结果

成功运行后，你应该看到：
- C++ 扩展编译成功
- ReLU 函数测试通过
- 性能分析完成
- 加速比计算结果

## 下一步

测试通过后，你可以：
1. 实现自己的 C++ 算子
2. 集成到 AIKG 工作流中
3. 进行性能优化
4. 扩展到其他数据类型和算子
