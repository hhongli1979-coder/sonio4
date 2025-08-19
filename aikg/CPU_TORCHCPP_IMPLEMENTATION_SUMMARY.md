# CPU torchcpp 后端实现总结

## 概述
本文档总结了在 AIKG 中添加 CPU 后端支持，使用 PyTorch C++ Extension 实现算子的完整工作。

## 实现的功能

### 1. 核心架构扩展
- **新增后端类型**: `BackendType` 支持 `"cpu"`
- **新增 DSL 类型**: `ImplType` 支持 `"torchcpp"`
- **新增架构类型**: `ArchType` 支持 `"x86_64"` 和 `"arm64"`
- **后端验证**: CPU 后端不强制校验具体架构

### 2. KernelVerifier 增强
- **验证目录生成**: 支持 CPU 后端的验证项目创建
- **文件生成策略**: 
  - `triton` DSL: 生成 `{op}_triton.py`
  - `swft` DSL: 生成 `{op}_{dsl}.py`
  - `torchcpp` DSL: 生成 `{op}_torchcpp.cpp` + `{op}_torchcpp.py`
- **性能分析**: CPU 后端复用 triton 的 JSON 结果读取路径

### 3. 模板系统更新
- **验证模板** (`kernel_verify_template.j2`): 支持 `torchcpp` DSL 的导入和执行
- **性能基准模板** (`prof_base_template.j2`): CPU 路径生成 `base_profile_result.json`
- **性能生成模板** (`prof_generation_template.j2`): CPU 路径生成 `generation_profile_result.json`

### 4. 配置系统
- **新增配置文件**: `config/default_torchcpp_config.yaml`
- **配置加载**: `load_config('torchcpp')` 支持

## 技术实现细节

### C++ 扩展生成
```python
# 自动生成的 Python 包装文件
import torch
from torch.utils.cpp_extension import load as load_ext

def _load_extension():
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE
    src_path = os.path.join(os.path.dirname(__file__), '{op_name}_torchcpp.cpp')
    name = '{module_name}'
    _EXT_MODULE = load_ext(name=name, sources=[src_path], extra_cflags=['-O3'], verbose=False)
    return _EXT_MODULE

def {impl_func_name}(*args, **kwargs):
    ext = _load_extension()
    fn = getattr(ext, '{impl_func_name}')
    return fn(*args, **kwargs)
```

### 性能测量策略
- **CPU 路径**: 使用 `time.perf_counter()` 进行循环测量
- **结果格式**: 生成与 triton 一致的 JSON 结构
- **数据字段**: `execution_time_ms`, `execution_time_us`, `warmup_times`, `run_times`, `method`

## 测试用例

### 1. 独立 C++ 扩展测试
- **文件**: `tests/st/test_torchcpp_extension.py`
- **功能**: 验证 C++ 扩展的编译和基本功能
- **覆盖**: float32, float16 数据类型，不同输入形状

### 2. AIKG 集成测试
- **文件**: `tests/st/test_kernel_verifier_cpu_torchcpp.py`
- **功能**: 验证完整的 AIKG 验证和性能分析流程
- **覆盖**: 基本验证、性能分析、多架构支持

### 3. 示例算子实现
- **文件**: `tests/resources/relu_op/relu_torchcpp.cpp`
- **功能**: ReLU 算子的 C++ 实现
- **特性**: 支持 float32/float16，自动类型转换，形状保持

## 使用方法

### 1. 基本验证
```python
verifier = KernelVerifier(
    op_name="relu",
    framework_code=framework_code,
    framework="torch",
    dsl="torchcpp",
    backend="cpu",
    arch="x86_64",
    config=load_config('torchcpp')
)
result, error_log = verifier.run(task_info)
```

### 2. 性能分析
```python
gen_time, base_time, speedup = verifier.run_profile(
    current_step=0, 
    device_id=device_id, 
    profile_settings={"run_times": 50, "warmup_times": 5}
)
```

## 依赖要求

### 系统依赖
- C++ 编译器 (gcc/clang)
- Python 开发头文件
- 足够的内存用于编译

### Python 依赖
- PyTorch >= 1.9.0
- 其他 AIKG 依赖

## 性能特点

### 优势
- **编译优化**: 使用 `-O3` 优化标志
- **缓存机制**: 利用 PyTorch 的扩展缓存
- **类型安全**: 支持多种数据类型
- **内存效率**: 就地操作，最小化内存分配

### 限制
- **首次编译**: 需要编译时间
- **平台依赖**: 需要目标平台的编译器
- **调试复杂度**: C++ 错误调试相对复杂

## 扩展性

### 支持新算子
1. 实现 C++ 算子函数
2. 在 `PYBIND11_MODULE` 中注册
3. 确保函数签名与 Python 接口一致

### 支持新数据类型
1. 在 C++ 代码中添加类型检查
2. 实现对应的计算逻辑
3. 更新类型转换逻辑

### 支持新后端
1. 在 `BackendType` 中添加新类型
2. 在 `gen_verify_project` 中添加生成逻辑
3. 在模板中添加对应的分支

## 故障排除

### 常见问题
1. **编译失败**: 检查编译器、依赖库、PyTorch 版本
2. **运行时错误**: 检查函数名、数据类型、内存访问
3. **性能异常**: 检查计时逻辑、JSON 生成、文件权限
4. **libstdc++版本冲突**: 当遇到类似 `version 'CXXABI_1.3.15' not found` 或 `version 'GLIBCXX_3.4.32' not found` 的错误时，可以通过设置环境变量 `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` 来解决。

### 调试技巧
1. 使用 `verbose=True` 查看编译详情
2. 检查 `~/.cache/torch_extensions/` 缓存目录
3. 验证 C++ 扩展的独立测试
4. 使用 `LD_PRELOAD` 解决库版本冲突问题

## 运行测试

要运行 CPU 后端的 torchcpp DSL 测试，需要设置正确的环境变量以解决可能的 libstdc++ 版本冲突：

```bash
# 运行基本功能测试
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python -m pytest tests/st/test_kernel_verifier_cpu_torchcpp.py::test_kernel_verifier_cpu_torchcpp -v

# 运行所有测试
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python -m pytest tests/st/test_kernel_verifier_cpu_torchcpp.py -v
```

## 总结

本次实现成功为 AIKG 添加了完整的 CPU 后端支持，通过 PyTorch C++ Extension 实现了高效的算子执行。主要特点包括：

- **完整的架构支持**: 从类型定义到模板生成的完整链路
- **高效的性能测量**: 复用现有性能分析框架
- **灵活的扩展机制**: 支持多种数据类型和算子
- **全面的测试覆盖**: 从单元测试到集成测试的完整验证

该实现为 AIKG 在 CPU 环境下的算子优化和性能分析提供了坚实的基础，同时保持了与现有 GPU/Ascend 后端的架构一致性。
