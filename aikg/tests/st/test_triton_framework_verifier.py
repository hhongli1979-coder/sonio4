# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import textwrap
import pytest
from ai_kernel_generator.core.verifier.kernel_verifier import KernelVerifier
from ai_kernel_generator.utils.common_utils import create_log_dir
from ai_kernel_generator.config.config_validator import load_config

device_id = os.getenv("DEVICE_ID", 1)


@pytest.mark.level0
@pytest.mark.inductor_triton_framework
@pytest.mark.triton
@pytest.mark.ascend
@pytest.mark.ascend910b4
@pytest.mark.parametrize("op_name", ["relu"])
def test_inductor_triton_framework_verifier_ascend910b4(op_name):
    """测试inductor_triton framework在ascend910b4上的验证功能"""
    framework = "inductor_triton"  # 使用inductor_triton作为framework
    dsl = "triton"        # 生成triton代码
    backend = "ascend"
    arch = "ascend910b4"
    config = load_config(dsl)  # unused
    
    # 读取inductor_triton framework实现代码（基准实现）
    framework_code_file = "./triton_task.py"
    with open(framework_code_file, "r", encoding="utf-8") as f:
        framework_code_str = textwrap.dedent(f.read())

    # 模拟生成的triton代码（待验证的实现）
    # 在实际使用中，这将是Coder Agent生成的代码
    generated_triton_code = '''
import torch
import triton
import triton.language as tl

@triton.jit
def relu_triton_triton(
    input_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Generated Triton ReLU kernel - 这是生成的代码
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    # 加载输入数据
    x = tl.load(input_ptr + offsets, mask=mask)
    # ReLU操作：max(0, x) - 使用different implementation
    output = tl.maximum(x, 0.0)  # 使用tl.maximum而不是tl.where来测试等价性
    # 存储结果
    tl.store(output_ptr + offsets, output, mask=mask)

def relu_triton_inductor_triton(*inputs):
    """
    Generated triton function wrapper
    """
    x = inputs[0]
    output = torch.empty_like(x)
    n_elements = output.numel()
    
    def grid(meta): 
        return (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    
    # 启动生成的triton内核
    relu_triton_triton[grid](x, output, n_elements, BLOCK_SIZE=256)
    return output
'''

    log_dir = create_log_dir(f'{op_name}_{framework}_{backend}_{arch}_{dsl}_test')
    impl_func_name = f"{op_name}_{dsl}_{framework}"
    
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=framework_code_str,
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name=impl_func_name,
        config=config
    )
    
    task_info = {}
    task_info["coder_code"] = generated_triton_code
    
    result, error_log = verifier.run(task_info, device_id=device_id)
    assert result, f"验证失败: {error_log}"


@pytest.mark.level0  
@pytest.mark.inductor_triton_framework
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.a100
@pytest.mark.parametrize("op_name", ["relu"])
def test_inductor_triton_framework_verifier_a100(op_name):
    """测试inductor_triton framework在a100上的验证功能"""
    framework = "inductor_triton"  # 使用inductor_triton作为framework
    dsl = "triton"        # 生成triton代码
    backend = "cuda"
    arch = "a100"
    config = load_config(dsl)  # unused
    
    # 读取inductor_triton framework实现代码（基准实现）
    framework_code_file = "./triton_task.py"
    with open(framework_code_file, "r", encoding="utf-8") as f:
        framework_code_str = textwrap.dedent(f.read())

    # 模拟生成的triton代码（待验证的实现）
    generated_triton_code = '''
import torch
import triton
import triton.language as tl

@triton.jit
def relu_triton_triton(
    input_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Generated Triton ReLU kernel for CUDA - 这是生成的代码
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    # 加载输入数据
    x = tl.load(input_ptr + offsets, mask=mask)
    # ReLU操作：max(0, x) - 使用不同的实现但等价
    zero = tl.zeros_like(x)
    output = tl.maximum(x, zero)  # 另一种等价的ReLU实现
    # 存储结果
    tl.store(output_ptr + offsets, output, mask=mask)

def relu_triton_inductor_triton(*inputs):
    """
    Generated triton function wrapper for CUDA
    """
    x = inputs[0]
    output = torch.empty_like(x)
    n_elements = output.numel()
    
    def grid(meta): 
        return (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    
    # 启动生成的triton内核
    relu_triton_triton[grid](x, output, n_elements, BLOCK_SIZE=256)
    return output
'''

    log_dir = create_log_dir(f'{op_name}_{framework}_{backend}_{arch}_{dsl}_test')
    impl_func_name = f"{op_name}_{dsl}_{framework}"
    
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=framework_code_str,
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name=impl_func_name,
        config=config
    )
    
    task_info = {}
    task_info["coder_code"] = generated_triton_code
    
    result, error_log = verifier.run(task_info, device_id=device_id)
    assert result, f"验证失败: {error_log}"


@pytest.mark.level0
@pytest.mark.inductor_triton_framework
@pytest.mark.triton
@pytest.mark.ascend
@pytest.mark.ascend910b4
@pytest.mark.profiling
@pytest.mark.parametrize("op_name", ["relu"])
def test_inductor_triton_framework_profiling_ascend910b4(op_name):
    """测试inductor_triton framework在ascend910b4上的性能分析功能"""
    framework = "inductor_triton"  # 使用inductor_triton作为framework
    dsl = "triton"        # 生成triton代码
    backend = "ascend"
    arch = "ascend910b4"
    config = load_config(dsl)  # unused
    
    # 读取inductor_triton framework实现代码（基准实现）
    framework_code_file = "./triton_task.py"
    with open(framework_code_file, "r", encoding="utf-8") as f:
        framework_code_str = textwrap.dedent(f.read())

    # 模拟优化的triton代码（用于性能比较）
    optimized_triton_code = '''
import torch
import triton
import triton.language as tl

@triton.jit
def relu_triton_triton(
    input_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Optimized Triton ReLU kernel - 优化版本
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    # 向量化加载
    x = tl.load(input_ptr + offsets, mask=mask)
    # 优化的ReLU：直接比较，避免函数调用
    output = tl.where(x > 0, x, 0.0)
    # 向量化存储
    tl.store(output_ptr + offsets, output, mask=mask)

def relu_triton_inductor_triton(*inputs):
    """
    Optimized triton function wrapper
    """
    x = inputs[0]
    output = torch.empty_like(x)
    n_elements = output.numel()
    
    # 使用更大的block size提升性能
    def grid(meta): 
        return (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    
    relu_triton_triton[grid](x, output, n_elements, BLOCK_SIZE=512)
    return output
'''

    log_dir = create_log_dir(f'{op_name}_{framework}_{backend}_{arch}_{dsl}_profiling_test')
    impl_func_name = f"{op_name}_{dsl}_{framework}"
    
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=framework_code_str,
        task_id="triton_framework_profiling_test_001",
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name=impl_func_name,
        config=config
    )
    
    task_info = {}
    task_info["coder_code"] = optimized_triton_code

    # 先进行验证，确保验证通过
    result, error_log = verifier.run(task_info, device_id=device_id)
    assert result, f"验证失败: {error_log}"

    # 进行性能分析：比较基准triton实现和优化triton实现
    profile_settings = {
        "run_times": 50,
        "warmup_times": 5
    }
    gen_time, base_time, speedup = verifier.run_profile(
        current_step=0, device_id=device_id, profile_settings=profile_settings)

    print(f"Inductor Triton framework baseline performance: {base_time:.2f} us")
    print(f"Generated triton kernel performance: {gen_time:.2f} us")
    print(f"Speedup: {speedup:.2f}x")
    
    # inductor_triton framework的性能比较是triton vs triton，期望接近1.0x
    assert speedup > 0.5, f"性能差异过大: {speedup}x"


@pytest.mark.level0
@pytest.mark.inductor_triton_framework  
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.a100
@pytest.mark.profiling
@pytest.mark.parametrize("op_name", ["relu"])
def test_inductor_triton_framework_profiling_a100(op_name):
    """测试inductor_triton framework在a100上的性能分析功能"""
    framework = "inductor_triton"  # 使用inductor_triton作为framework
    dsl = "triton"        # 生成triton代码
    backend = "cuda"
    arch = "a100"
    config = load_config(dsl)  # unused
    
    # 读取inductor_triton framework实现代码（基准实现）
    framework_code_file = "./triton_task.py"
    with open(framework_code_file, "r", encoding="utf-8") as f:
        framework_code_str = textwrap.dedent(f.read())

    # 模拟优化的triton代码（用于性能比较）
    optimized_triton_code = '''
import torch
import triton
import triton.language as tl

@triton.jit
def relu_triton_triton(
    input_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Optimized Triton ReLU kernel for CUDA - 优化版本
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    # CUDA优化：更高效的内存访问
    x = tl.load(input_ptr + offsets, mask=mask)
    # CUDA优化的ReLU
    output = tl.where(x > 0, x, 0.0)
    tl.store(output_ptr + offsets, output, mask=mask)

def relu_triton_inductor_triton(*inputs):
    """
    Optimized triton function wrapper for CUDA
    """
    x = inputs[0]
    output = torch.empty_like(x)
    n_elements = output.numel()
    
    # CUDA优化：调整block size
    def grid(meta): 
        return (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    
    relu_triton_triton[grid](x, output, n_elements, BLOCK_SIZE=1024)
    return output
'''

    log_dir = create_log_dir(f'{op_name}_{framework}_{backend}_{arch}_{dsl}_profiling_test')
    impl_func_name = f"{op_name}_{dsl}_{framework}"
    
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=framework_code_str,
        task_id="triton_framework_profiling_test_001",
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name=impl_func_name,
        config=config
    )
    
    task_info = {}
    task_info["coder_code"] = optimized_triton_code

    # 先进行验证，确保验证通过
    result, error_log = verifier.run(task_info, device_id=device_id)
    assert result, f"验证失败: {error_log}"

    # 进行性能分析
    profile_settings = {
        "run_times": 50,
        "warmup_times": 5
    }
    gen_time, base_time, speedup = verifier.run_profile(
        current_step=0, device_id=device_id, profile_settings=profile_settings)

    print(f"Triton framework baseline performance: {base_time:.2f} us")
    print(f"Generated triton kernel performance: {gen_time:.2f} us")  
    print(f"Speedup: {speedup:.2f}x")
    
    # triton framework的性能比较是triton vs triton，期望接近1.0x
    assert speedup > 0.5, f"性能差异过大: {speedup}x"
