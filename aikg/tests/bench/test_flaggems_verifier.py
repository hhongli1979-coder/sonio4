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

import textwrap
import pytest
from ai_kernel_generator.core.verifier.kernel_verifier import KernelVerifier
from ai_kernel_generator.utils.common_utils import create_log_dir
from ai_kernel_generator.config.config_validator import load_config
from ..utils import get_device_id

device_id = get_device_id()


@pytest.mark.level0
@pytest.mark.torch
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.a100
@pytest.mark.parametrize("op_name", [
    "gelu_and_mul",
    "silu_and_mul",
    "outer",
    "fused_add_rms_norm",
    "instance_norm",
    "skip_layer_norm",
    "weight_norm",
    "cross_entropy_loss",
    "apply_rotary_pos_emb",
    "topk_softmax",
    "reshape_and_cache",
    "reshape_and_cache_flash",
    "concat_and_cache_mla",
    # "flash_mla",
    # "moe_align_block_size",
    "rwkv_ka_fusion",
    "rwkv_mm_sparsity",
])
def test_flaggems_verifier_a100(op_name):
    """FlagGems算子验证测试（triton_cuda + a100）"""
    framework = "torch"
    dsl = "triton_cuda"
    backend = "cuda"
    arch = "a100"
    config = load_config(dsl, backend=backend)
    
    # 读取FlagGems算子的框架实现代码（Model类）
    op_task_file = f"./benchmark/aikgbench/flaggems/{op_name}.py"
    with open(op_task_file, "r", encoding="utf-8") as f:
        framework_code = f.read()
    
    # 将ModelFlaggems替换为ModelNew供KernelVerifier使用
    kernel_code = framework_code.replace("ModelFlaggems", "ModelNew")
    
    log_dir = create_log_dir(f'{op_name}_flaggems_{framework}_{backend}_{arch}_{dsl}_test')
    
    # 使用ModelNew作为实现类（已在kernel_code中替换）
    impl_func_name = "ModelNew"
    
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=framework_code,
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
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.a100
@pytest.mark.profiling
@pytest.mark.parametrize("op_name", [
    "gelu_and_mul",
    "silu_and_mul",
    "outer",
    "fused_add_rms_norm",
    "instance_norm",
    "skip_layer_norm",
    "weight_norm",
    "cross_entropy_loss",
    "apply_rotary_pos_emb",
    "topk_softmax",
    "reshape_and_cache",
    "reshape_and_cache_flash",
    "concat_and_cache_mla",
    # "flash_mla",
    # "moe_align_block_size",
    "rwkv_ka_fusion",
    "rwkv_mm_sparsity",
])
def test_flaggems_verifier_profiling_a100(op_name):
    """FlagGems算子性能测试（triton_cuda + a100）"""
    framework = "torch"
    dsl = "triton_cuda"
    backend = "cuda"
    arch = "a100"
    config = load_config(dsl, backend=backend)
    
    # 读取FlagGems算子的框架实现代码
    op_task_file = f"./benchmark/aikgbench/flaggems/{op_name}.py"
    with open(op_task_file, "r", encoding="utf-8") as f:
        framework_code = f.read()
    
    # 将ModelFlaggems替换为ModelNew供KernelVerifier使用
    kernel_code = framework_code.replace("ModelFlaggems", "ModelNew")
    
    log_dir = create_log_dir(f'{op_name}_flaggems_{framework}_{backend}_{arch}_{dsl}_profiling_test')
    impl_func_name = "ModelNew"
    
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=framework_code,
        task_id=f"{op_name}_profiling_test_001",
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
    result = verifier.run_profile(
        current_step=0, device_id=device_id, profile_settings=profile_settings)
    gen_time = result['gen_time']
    base_time = result['base_time']
    speedup = result['speedup']
    
    print(f"\n{op_name} Profiling Results:")
    print(f"Model (PyTorch) performance: {base_time:.2f} us")
    print(f"ModelFlaggems (FlagGems) performance: {gen_time:.2f} us")
    print(f"Speedup: {speedup:.2f}x")

