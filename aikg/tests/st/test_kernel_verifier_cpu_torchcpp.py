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
import torch
from ai_kernel_generator.core.verifier.kernel_verifier import KernelVerifier
from ai_kernel_generator.utils.common_utils import create_log_dir
from ai_kernel_generator.config.config_validator import load_config

device_id = os.getenv("DEVICE_ID", 0)


@pytest.mark.level0
@pytest.mark.torch
@pytest.mark.torchcpp
@pytest.mark.cpu
@pytest.mark.parametrize("op_name", ["relu"])
def test_kernel_verifier_cpu_torchcpp(op_name):
    """测试 CPU 后端的 torchcpp DSL 基本功能"""
    framework = "torch"
    dsl = "torchcpp"
    backend = "cpu"
    arch = "x86_64"
    config = load_config(dsl)
    
    # 读取框架实现代码
    op_task_file = f"./tests/resources/{op_name}_op/{op_name}_{framework}.py"
    with open(op_task_file, "r", encoding="utf-8") as f:
        op_task_str = textwrap.dedent(f.read())

    # 读取 C++ 实现代码
    kernel_path = f"./tests/resources/{op_name}_op/{op_name}_{dsl}.cpp"
    with open(kernel_path, "r", encoding="utf-8") as f:
        kernel_code = f.read()

    log_dir = create_log_dir(f'{op_name}_{framework}_{backend}_{arch}_{dsl}_test')
    impl_func_name = f"{op_name}_{dsl}_{framework}"
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=op_task_str,
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name=impl_func_name,
        config=config
    )
    task_info = {}
    task_info["coder_code"] = kernel_code
    result, error_log = verifier.run(task_info, device_id=device_id)
    assert result, f"验证失败: {error_log}"


@pytest.mark.level0
@pytest.mark.torch
@pytest.mark.torchcpp
@pytest.mark.cpu
@pytest.mark.parametrize("op_name", ["relu"])
def test_kernel_verifier_cpu_torchcpp_float16(op_name):
    """测试 CPU 后端的 torchcpp DSL 在 float16 数据类型下的功能"""
    framework = "torch"
    dsl = "torchcpp"
    backend = "cpu"
    arch = "x86_64"
    config = load_config(dsl)
    
    # 读取框架实现代码
    op_task_file = f"./tests/resources/{op_name}_op/{op_name}_{framework}.py"
    with open(op_task_file, "r", encoding="utf-8") as f:
        op_task_str = textwrap.dedent(f.read())

    # 读取 C++ 实现代码
    kernel_path = f"./tests/resources/{op_name}_op/{op_name}_{dsl}.cpp"
    with open(kernel_path, "r", encoding="utf-8") as f:
        kernel_code = f.read()

    log_dir = create_log_dir(f'{op_name}_{framework}_{backend}_{arch}_{dsl}_float16_test')
    impl_func_name = f"{op_name}_{dsl}_{framework}"
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=op_task_str,
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name=impl_func_name,
        config=config
    )
    task_info = {}
    task_info["coder_code"] = kernel_code
    result, error_log = verifier.run(task_info, device_id=device_id)
    assert result, f"float16 验证失败: {error_log}"


@pytest.mark.level0
@pytest.mark.torch
@pytest.mark.torchcpp
@pytest.mark.cpu
@pytest.mark.profiling
@pytest.mark.parametrize("op_name", ["relu"])
def test_kernel_verifier_profiling_cpu_torchcpp(op_name):
    """测试 CPU 后端的 torchcpp DSL 性能分析功能"""
    framework = "torch"
    dsl = "torchcpp"
    backend = "cpu"
    arch = "x86_64"
    config = load_config(dsl)
    
    # 读取框架实现代码
    op_task_file = f"./tests/resources/{op_name}_op/{op_name}_{framework}.py"
    with open(op_task_file, "r", encoding="utf-8") as f:
        op_task_str = textwrap.dedent(f.read())

    # 读取 C++ 实现代码
    kernel_path = f"./tests/resources/{op_name}_op/{op_name}_{dsl}.cpp"
    with open(kernel_path, "r", encoding="utf-8") as f:
        kernel_code = f.read()

    log_dir = create_log_dir(f'{op_name}_{framework}_{backend}_{arch}_{dsl}_profiling_test')
    impl_func_name = f"{op_name}_{dsl}_{framework}"
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=op_task_str,
        task_id="profiling_test_001",
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name=impl_func_name,
        config=config
    )
    task_info = {}
    task_info["coder_code"] = kernel_code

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

    print(f"orig performance is {base_time:.2f} us")
    print(f"aikg performance is {gen_time:.2f} us")
    print(f"speedup is {speedup:.2f}x")
    
    # 验证性能结果的有效性
    assert base_time > 0, "基准时间应该大于0"
    assert gen_time > 0, "生成时间应该大于0"
    assert speedup > 0, "加速比应该大于0"


@pytest.mark.level0
@pytest.mark.torch
@pytest.mark.torchcpp
@pytest.mark.cpu
@pytest.mark.parametrize("op_name", ["relu"])
def test_kernel_verifier_cpu_torchcpp_arm64(op_name):
    """测试 CPU 后端的 torchcpp DSL 在 ARM64 架构下的功能"""
    framework = "torch"
    dsl = "torchcpp"
    backend = "cpu"
    arch = "arm64"  # 测试 ARM64 架构
    config = load_config(dsl)
    
    # 读取框架实现代码
    op_task_file = f"./tests/resources/{op_name}_op/{op_name}_{framework}.py"
    with open(op_task_file, "r", encoding="utf-8") as f:
        op_task_str = textwrap.dedent(f.read())

    # 读取 C++ 实现代码
    kernel_path = f"./tests/resources/{op_name}_op/{op_name}_{dsl}.cpp"
    with open(kernel_path, "r", encoding="utf-8") as f:
        kernel_code = f.read()

    log_dir = create_log_dir(f'{op_name}_{framework}_{backend}_{arch}_{dsl}_test')
    impl_func_name = f"{op_name}_{dsl}_{framework}"
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=op_task_str,
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name=impl_func_name,
        config=config
    )
    task_info = {}
    task_info["coder_code"] = kernel_code
    result, error_log = verifier.run(task_info, device_id=device_id)
    assert result, f"ARM64 验证失败: {error_log}"
