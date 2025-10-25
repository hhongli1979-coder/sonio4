#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd

"""
GraphPlan 功能测试
测试 GraphPlanAgent 和 GraphPlanTask 的完整流程
"""

import asyncio
import yaml
import os
import sys
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from ai_kernel_generator import get_project_root
from ai_kernel_generator.core.async_pool.device_pool import DevicePool
from ai_kernel_generator.experimental.graph_plan import GraphPlanTask


async def test_graph_plan_cpu():
    """
    测试 GraphPlanTask 在 CPU + 真实 LLM 模式下的完整流程
    """
    print("\n" + "="*80)
    print("GraphPlanTask 测试 - CPU 真实 LLM 模式")
    print("="*80)
    
    # 准备测试代码（使用torch，因为torch支持cpu后端）
    task_desc = """
import torch

def elemwise_fusion_example(a, b, c):
    '''简单的elementwise操作，适合融合优化'''
    # 加法
    x = a + b
    # 乘法
    y = x * c
    # ReLU
    z = torch.relu(y)
    return z

# 测试
N, M = 1024, 512
a = torch.randn(N, M)
b = torch.randn(N, M)
c = torch.randn(N, M)
result = elemwise_fusion_example(a, b, c)
print(f"Result shape: {result.shape}")
"""

    # 配置（使用真实LLM）
    config = {
        "agent_model_config": {
            "graph_plan": "sflow_qwen_32b",
            "conductor": "sflow_qwen_32b"
        },
        "log_dir": "~/aikg_logs",
        "workflow_config_path": os.path.join(
            get_project_root(),
            "experimental/graph_plan/graph_plan_workflow.yaml"
        ),
        "docs_dir": {
            "graphplanagent": "experimental/graph_plan/strategies"
        },
        "verify_timeout": 60,
        "graph_plan": {
            "use_mock_llm": False,  # 使用真实LLM进行代码分析
            "enabled_strategies": ["elemwise_fusion"]
        }
    }
    
    print("\n配置:")
    print(f"  - 使用真实 LLM: {not config['graph_plan']['use_mock_llm']}")
    print(f"  - LLM Model: {config['agent_model_config']['graph_plan']}")
    print(f"  - Backend: cpu")
    print(f"  - Arch: x86_64")
    print(f"  - Framework: torch")

    # 创建设备池
    device_pool = DevicePool([0])

    # 创建任务（使用短UUID生成唯一ID，参考aikg标准做法）
    import uuid
    task_id = str(uuid.uuid4())[:8]  # 使用UUID前8位，类似Task_1zvxllmm的格式
    print(f"\n创建 GraphPlanTask (task_id: {task_id})...")
    task = GraphPlanTask(
        op_name="elemwise_fusion_test",
        task_desc=task_desc,
        task_id=task_id,
        backend="cpu",
        arch="x86_64",
        dsl="cpp",
        config=config,
        device_pool=device_pool,
        framework="torch"
    )

    # 运行任务
    print("\n" + "-"*80)
    print("开始运行工作流...")
    print("-"*80)
    
    try:
        op_name, success, task_info = await task.run()
        
        print("\n" + "="*80)
        print("任务执行完成")
        print("="*80)
        print(f"算子名称: {op_name}")
        print(f"执行状态: {'✅ 成功' if success else '❌ 失败'}")
        
        # 输出生成的代码
        if "graph_plan_code" in task_info:
            print("\n" + "-"*80)
            print("GraphPlanAgent 生成的代码:")
            print("-"*80)
            print(task_info["graph_plan_code"])
            print("-"*80)
        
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


async def test_graph_plan_ascend():
    """
    测试 GraphPlanTask 在 Ascend910B4 + 真实 LLM 模式下的完整流程
    """
    print("\n" + "="*80)
    print("GraphPlanTask 测试 - Ascend910B4 真实 LLM 模式")
    print("="*80)
    
    # 准备测试代码（使用torch_npu）
    task_desc = """
import torch
import torch_npu

class Model(torch.nn.Module):
    '''简单的elementwise操作，适合融合优化（Ascend910B4）'''
    def __init__(self):
        super().__init__()
    
    def forward(self, a, b, c):
        # 加法
        x = a + b
        # 乘法
        y = x * c
        # ReLU
        z = torch.relu(y)
        return z

def get_init_inputs():
    return []

def get_inputs():
    N, M = 1024, 512
    a = torch.randn(N, M)
    b = torch.randn(N, M)
    c = torch.randn(N, M)
    return [a, b, c]
"""

    # 配置（使用真实LLM）
    config = {
        "agent_model_config": {
            "graph_plan": "vllm_deepseek_r1_default",
            "conductor": "vllm_deepseek_r1_default"
        },
        "log_dir": "~/aikg_logs",
        "workflow_config_path": os.path.join(
            get_project_root(),
            "experimental/graph_plan/graph_plan_workflow.yaml"
        ),
        "docs_dir": {
            "graphplanagent": "experimental/graph_plan/strategies"
        },
        "verify_timeout": 300,
        "graph_plan": {
            "use_mock_llm": False,  # 使用真实LLM进行代码分析
            "enabled_strategies": ["elemwise_fusion"]
        }
    }
    
    print("\n配置:")
    print(f"  - 使用真实 LLM: {not config['graph_plan']['use_mock_llm']}")
    print(f"  - Backend: ascend")
    print(f"  - Arch: ascend910b4")
    print(f"  - Framework: torch")
    print(f"  - DSL: triton")

    # 创建设备池
    device_pool = DevicePool([0])

    # 创建任务（使用短UUID生成唯一ID）
    import uuid
    task_id = str(uuid.uuid4())[:8]
    print(f"\n创建 GraphPlanTask (task_id: {task_id})...")
    task = GraphPlanTask(
        op_name="elemwise_fusion_ascend",
        task_desc=task_desc,
        task_id=task_id,
        backend="ascend",
        arch="ascend910b4",
        dsl="triton",
        config=config,
        device_pool=device_pool,
        framework="torch"
    )

    # 运行任务
    print("\n" + "-"*80)
    print("开始运行工作流...")
    print("-"*80)
    
    try:
        op_name, success, task_info = await task.run()
        
        print("\n" + "="*80)
        print("任务执行完成")
        print("="*80)
        print(f"算子名称: {op_name}")
        print(f"执行状态: {'✅ 成功' if success else '❌ 失败'}")
        
        # 输出生成的代码
        if "graph_plan_code" in task_info:
            print("\n" + "-"*80)
            print("GraphPlanAgent 生成的代码:")
            print("-"*80)
            print(task_info["graph_plan_code"])
            print("-"*80)
        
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
    import argparse
    
    parser = argparse.ArgumentParser(description='GraphPlan 功能测试')
    parser.add_argument('--backend', type=str, default='cpu', 
                       choices=['cpu', 'ascend'],
                       help='测试后端: cpu 或 ascend (默认: cpu)')
    args = parser.parse_args()
    
    print("\n" + "#"*80)
    print("# GraphPlan 功能测试")
    print("#"*80)
    
    if args.backend == 'cpu':
        success = asyncio.run(test_graph_plan_cpu())
    elif args.backend == 'ascend':
        success = asyncio.run(test_graph_plan_ascend())
    else:
        print(f"不支持的后端: {args.backend}")
        return 1
    
    print("\n" + "#"*80)
    if success:
        print("# ✅ 测试通过")
    else:
        print("# ❌ 测试失败")
    print("#"*80 + "\n")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

