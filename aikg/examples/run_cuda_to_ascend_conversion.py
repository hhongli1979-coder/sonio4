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

"""
Triton-CUDA到Triton-Ascend转换示例

配置并调用工具函数实现自动转换。

使用方法：
    # 1. 配置本文件中的参数
    
    # 2. GPU机器上运行（自动生成参考数据）
    python examples/run_cuda_to_ascend_conversion.py
    
    # 3. 传输数据到NPU机器
    scp -r ~/triton_cuda_output user@npu-machine:~/
    
    # 4. NPU机器上运行（自动执行AIKG转换）
    python examples/run_cuda_to_ascend_conversion.py
"""

import sys
import asyncio
import tempfile
from pathlib import Path

# 导入工具函数
from ai_kernel_generator.utils.cuda_to_ascend_utils import (
    check_cuda_available,
    check_npu_available,
    run_cuda_pipeline,
    run_npu_pipeline,
    extract_op_name
)

# ==================== 配置区域 ====================

# Triton-CUDA文件路径（绝对路径）
# 如果为None，则使用下面的TASK_DESC
TRITON_CUDA_FILE = None

# 算子名称（如果为None，则使用 aikg_文件名）
OP_NAME = 'aikg_19_ReLU'

# 参考数据目录
REFERENCE_DIR = "~/triton_cuda_output"

# SCP配置（可选）
USE_SCP = False
SCP_TARGET = "user@npu-server:~/triton_cuda_output"
SCP_PASSWORD = None

# AIKG配置
# 方式1：直接指定配置文件路径
CONFIG_PATH = "./python/ai_kernel_generator/config/vllm_triton_ascend_evolve_config.yaml"
# 方式2：使用默认配置（当CONFIG_PATH为None时使用）
DSL = "triton_ascend"  # DSL类型，用于选择默认配置
BACKEND = "ascend"
ARCH = "ascend910b4"
FRAMEWORK = "torch"
WORKFLOW = "default_workflow"

# 设备配置
# 单设备: DEVICE_IDS = [0]
# 多设备: DEVICE_IDS = [0, 1, 2, 3]  # 并行使用4个NPU设备
# None: 从环境变量DEVICE_ID获取，默认为0
DEVICE_IDS = None

# Triton-CUDA代码（如果TRITON_CUDA_FILE为None时使用）
TASK_DESC = '''
import torch
import triton
import triton.language as tl
import torch.nn as nn

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return []

@triton.jit
def aikg_kernelbench_19_ReLU_kernel(
    input_ptr, output_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    result = tl.where(data > 0, data, 0.0)
    
    tl.store(output_ptr + offsets, result, mask=mask)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_elements = x.numel()
        output = torch.empty_like(x)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        
        aikg_kernelbench_19_ReLU_kernel[grid](
            x, output, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        
        return output
'''

# ==================== 配置区域结束 ====================


def main():
    """主函数：自动检测环境并调用相应函数"""
    print("\n" + "="*60)
    print("Triton-CUDA到Triton-Ascend自动转换工具")
    print("="*60)
    
    # 确定算子名称
    op_name = OP_NAME
    if not op_name and TRITON_CUDA_FILE:
        op_name = extract_op_name(TRITON_CUDA_FILE)
    
    print(f"\n配置信息:")
    print(f"  算子名称: {op_name}")
    print(f"  参考数据目录: {REFERENCE_DIR}")
    if TRITON_CUDA_FILE:
        print(f"  Triton-CUDA文件: {TRITON_CUDA_FILE}")
    else:
        print(f"  Triton-CUDA文件: (使用TASK_DESC)")
    
    # 检测环境
    print(f"\n检测运行环境...")
    is_cuda = check_cuda_available()
    is_npu = check_npu_available()
    
    print(f"  CUDA可用: {is_cuda}")
    print(f"  NPU可用: {is_npu}")
    
    # 处理临时文件
    temp_file = None
    triton_file = TRITON_CUDA_FILE
    
    if not triton_file:
        # 从TASK_DESC创建临时文件
        print("\n[INFO] 从TASK_DESC创建临时文件")
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, 
                                         prefix=f'{op_name}_') as f:
            f.write(TASK_DESC)
            temp_file = f.name
            triton_file = temp_file
        print(f"[INFO] 临时文件: {temp_file}")
    
    try:
        # 根据环境执行相应流程
        if is_cuda and not is_npu:
            # CUDA环境：生成参考数据
            print("\n" + "="*60)
            print("CUDA环境 - 调用 run_cuda_pipeline()")
            print("="*60)
            success = run_cuda_pipeline(
                triton_file, op_name, REFERENCE_DIR, 
                USE_SCP, SCP_TARGET, SCP_PASSWORD
            )
            
        elif is_npu and not is_cuda:
            # NPU环境：运行AIKG转换
            print("\n" + "="*60)
            print("NPU环境 - 调用 run_npu_pipeline()")
            print("="*60)
            success = asyncio.run(run_npu_pipeline(
                op_name, REFERENCE_DIR, DSL, 
                BACKEND, ARCH, FRAMEWORK, WORKFLOW, CONFIG_PATH, DEVICE_IDS
            ))
            
        elif is_cuda and is_npu:
            print("\n[WARN] 同时检测到CUDA和NPU环境")
            print("[INFO] 默认执行CUDA流程")
            success = run_cuda_pipeline(
                triton_file, op_name, REFERENCE_DIR,
                USE_SCP, SCP_TARGET, SCP_PASSWORD
            )
            
        else:
            print("\n[ERROR] 未检测到CUDA或NPU环境")
            success = False
        
        # 输出结果
        print("\n" + "="*60)
        if success:
            print("流程执行成功")
        else:
            print("流程执行失败")
        print("="*60 + "\n")
        
        return 0 if success else 1
        
    finally:
        # 清理临时文件
        if temp_file:
            try:
                import os
                os.unlink(temp_file)
            except:
                pass


if __name__ == "__main__":
    sys.exit(main())
