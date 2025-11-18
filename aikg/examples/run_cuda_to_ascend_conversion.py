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

使用参考数据验证的转换流程：
1. GPU侧：生成参考数据（inputs + outputs）
2. 传输数据到NPU机器
3. NPU侧：使用参考数据验证AIKG生成的代码

使用方法：
    # GPU机器上生成参考数据
    python tools/generate_cuda_reference.py <triton_cuda_file> --op-name <op_name>
    
    # 传输数据
    scp -r ~/triton_cuda_output user@npu-machine:~/
    
    # NPU机器上运行此脚本
    python examples/run_cuda_to_ascend_conversion.py
"""

from ai_kernel_generator.config.config_validator import load_config
from ai_kernel_generator.core.async_pool.device_pool import DevicePool
from ai_kernel_generator.core.async_pool.task_pool import TaskPool
from ai_kernel_generator.core.task import Task
from ai_kernel_generator.utils.environment_check import check_env_for_task
import asyncio
import os

def get_op_name():
    """算子名称（需与GPU侧生成的参考数据一致）"""
    return 'aikg_19_ReLU'  # 默认格式：aikg_文件名


def get_task_desc():
    """
    任务描述：直接包含Triton-CUDA代码
    
    注意：这里直接提供Triton-CUDA代码作为输入
    AIKG会根据这个代码生成对应的Triton-Ascend版本
    """
    return '''
import torch
import torch.nn as nn


class Model(nn.Module):
    """
    ReLU激活函数模型
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算ReLU激活函数
        Args:
            x: 输入张量
        Returns:
            ReLU激活后的张量
        """
        return torch.relu(x)


batch_size = 16
dim = 16384


def get_inputs():
    x = torch.randn(batch_size, dim, dtype=torch.float16, device='cuda')
    return [x]


def get_init_inputs():
    return []  # No special initialization inputs needed
'''


async def run_cuda_to_ascend_conversion():
    """运行CUDA到Ascend的转换任务"""
    op_name = get_op_name()
    task_desc = get_task_desc()

    task_pool = TaskPool()
    device_pool = DevicePool([0])
    
    # 加载配置并启用参考数据模式
    config = load_config("triton_ascend", backend="ascend")
    
    # 启用参考数据验证
    config['use_reference_data'] = True
    reference_dir = os.path.expanduser("~/triton_cuda_output")
    config['reference_dir'] = reference_dir
    
    reference_file = os.path.join(reference_dir, op_name, f"{op_name}.pt")
    
    print(f"[INFO] 算子名称: {op_name}")
    print(f"[INFO] 参考数据模式: 已启用")
    print(f"[INFO] 参考数据目录: {reference_dir}")
    print(f"[INFO] 预期参考文件: {reference_file}")
    print(f"[INFO] 参考文件存在: {os.path.exists(reference_file)}")
    print("-" * 60)

    check_env_for_task("torch", "ascend", "triton_ascend", config)

    task = Task(
        op_name=op_name,
        task_desc=task_desc,
        task_id="cuda_to_ascend_0",
        dsl="triton_ascend",
        backend="ascend",
        arch="ascend910b4",
        config=config,
        device_pool=device_pool,
        framework="torch",
        workflow="default_workflow"
    )

    task_pool.create_task(task.run)
    results = await task_pool.wait_all()
    
    print("-" * 60)
    for op_name, result, task_info in results:
        if result:
            print(f"[SUCCESS] 任务 {op_name} 转换成功")
            print(f"\n生成的Triton-Ascend代码:")
            print("=" * 60)
            print(task_info.get('coder_code', ''))
            print("=" * 60)
        else:
            print(f"[FAILED] 任务 {op_name} 转换失败")
            error_log = task_info.get('verifier_error', 'Unknown error')
            print(f"\n错误信息:")
            print("=" * 60)
            print(error_log)
            print("=" * 60)


if __name__ == "__main__":
    asyncio.run(run_cuda_to_ascend_conversion())

