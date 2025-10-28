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

import asyncio
import argparse
import os
import uuid

from ai_kernel_generator.config.config_validator import load_config
from ai_kernel_generator.core.async_pool.device_pool import DevicePool
from ai_kernel_generator.experimental.graph_plan import GraphPlanTask

os.environ['AIKG_STREAM_OUTPUT'] = 'on'


def get_op_name():
    return 'fusion_example'


def get_task_desc():
    """
    获取任务描述（框架代码）
    这是一个简单的 Elementwise + Matmul + Reduction 融合示例
    """
    return '''
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, weight, bias):
        t1 = x * 2.0
        t2 = t1 + bias
        t3 = torch.sigmoid(t2)
        t4 = torch.matmul(t3, weight)
        t5 = torch.relu(t4)
        t6 = t5 + bias
        output = torch.sum(t6, dim=-1)
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(1000, 8192)
    weight = torch.randn(8192, 8192)
    bias = torch.randn(8192)
    return [x, weight, bias]
'''


async def run_graph_plan():
    """
    运行 GraphPlan 示例
    """
    op_name = get_op_name()
    task_desc = get_task_desc()

    print("\n" + "="*80)
    print("GraphPlan 示例 - Ascend910B4")
    print("="*80)

    # 加载配置
    config_file = './python/ai_kernel_generator/experimental/graph_plan/graph_plan_config_ascend.yaml'
    config = load_config(config_path=config_file)

    print("\n配置信息:")
    print(f"  - 配置文件: {config_file}")
    print(f"  - LLM Model: {config.get('agent_model_config', {}).get('graph_plan', 'N/A')}")
    print(f"  - Backend: ascend")
    print(f"  - Arch: ascend910b4")
    print(f"  - Framework: torch")
    print(f"  - DSL: triton")

    # 创建设备池
    device_pool = DevicePool([0])

    # 创建 GraphPlanTask
    task_id = str(uuid.uuid4())[:8]
    print(f"\n创建 GraphPlanTask (task_id: {task_id})...")
    
    task = GraphPlanTask(
        op_name=op_name,
        task_desc=task_desc,
        task_id=task_id,
        backend='ascend',
        arch='ascend910b4',
        dsl='triton',
        config=config,
        device_pool=device_pool,
        framework='torch'
    )

    # 运行任务
    print("\n" + "-"*80)
    print("开始运行 GraphPlan 工作流...")
    print("-"*80)

    try:
        op_name, success, task_info = await task.run()

        print("\n" + "="*80)
        print("任务执行完成")
        print("="*80)
        print(f"算子名称: {op_name}")
        print(f"执行状态: {'✅ 成功' if success else '❌ 失败'}")

        # 输出生成的融合代码（code0）
        if "graph_plan_code" in task_info:
            print("\n" + "="*80)
            print("融合代码 (code0) - 带PART标记:")
            print("="*80)
            print(task_info["graph_plan_code"])
            print("="*80)

        # 输出拆分后的独立代码（code1, code2, ...）
        if "split_codes" in task_info and task_info["split_codes"]:
            split_codes = task_info["split_codes"]
            print(f"\n找到 {len(split_codes)} 个拆分代码\n")

            for i, split_code in enumerate(split_codes, 1):
                print("="*80)
                print(f"拆分代码 PART[{i}] (code{i}):")
                print("="*80)
                print(split_code)
                print("="*80)

        # 验证结果
        if "verifier_result" in task_info:
            print(f"\nVerifier 结果: {task_info['verifier_result']}")

        return success

    except Exception as e:
        print("\n" + "="*80)
        print(f"❌ 任务执行失败: {e}")
        print("="*80)
        import traceback
        traceback.print_exc()
        return False


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='GraphPlan 示例运行脚本')
    parser.add_argument("--config", type=str, 
                        default="./python/ai_kernel_generator/experimental/graph_plan/graph_plan_config_ascend.yaml",
                        help="配置文件路径")
    args = parser.parse_args()

    print("\n" + "#"*80)
    print("# GraphPlan 示例运行")
    print("#"*80)

    success = asyncio.run(run_graph_plan())

    print("\n" + "#"*80)
    if success:
        print("# ✅ 运行成功")
    else:
        print("# ❌ 运行失败")
    print("#"*80 + "\n")

    return 0 if success else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())

