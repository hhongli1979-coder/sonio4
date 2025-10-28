#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd

"""
GraphPlan 功能测试 - Ascend 后端
测试 GraphPlanAgent 和 GraphPlanTask 在 Ascend910B4 上的完整流程
"""

import asyncio
import argparse
import os
import sys
import logging
import uuid

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from ai_kernel_generator.core.async_pool.device_pool import DevicePool
from ai_kernel_generator.experimental.graph_plan import GraphPlanTask
from ai_kernel_generator.config.config_validator import load_config


# ============================================================================
# Ascend 后端测试代码
# ============================================================================

TASK_DESC_ASCEND = """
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
        output = torch.mean(t6, dim=-1)
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(1000, 8192)
    weight = torch.randn(8192, 8192)
    bias = torch.randn(8192)
    return [x, weight, bias]
"""


# ============================================================================
# 测试函数
# ============================================================================

async def test_graph_plan_ascend():
    """
    GraphPlan Ascend910B4 后端测试
    测试复杂多算子组合的优化能力
    
    Returns:
        bool: 测试是否成功
    """
    print("\n" + "="*80)
    print("GraphPlanTask 测试 - Ascend910B4 真实 LLM 模式")
    print("="*80)
    
    # 从配置文件加载配置（标准流程）
    config_file = './python/ai_kernel_generator/experimental/graph_plan/graph_plan_config_ascend.yaml'
    config = load_config(config_path=config_file)
    
    print("\n配置:")
    print(f"  - 配置文件: {os.path.basename(config_file)}")
    print(f"  - LLM Model: {config.get('agent_model_config', {}).get('graph_plan', 'N/A')}")
    print(f"  - Backend: ascend")
    print(f"  - Arch: ascend910b4")
    print(f"  - Framework: torch")
    print(f"  - DSL: triton")

    # 创建设备池
    device_pool = DevicePool([0])

    # 创建任务（使用短UUID生成唯一ID）
    task_id = str(uuid.uuid4())[:8]
    print(f"\n创建 GraphPlanTask (task_id: {task_id})...")
    task = GraphPlanTask(
        op_name='complex_fusion_ascend',
        task_desc=TASK_DESC_ASCEND,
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
    print("开始运行工作流...")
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


# ============================================================================
# CUDA 后端测试代码
# ============================================================================

TASK_DESC_CUDA = """
import torch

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
        output = torch.mean(t6, dim=-1)
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(1000, 8192, device='cuda')
    weight = torch.randn(8192, 8192, device='cuda')
    bias = torch.randn(8192, device='cuda')
    return [x, weight, bias]
"""


# ============================================================================
# CPU 后端测试代码
# ============================================================================

TASK_DESC_CPU = """
import torch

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
        output = torch.mean(t6, dim=-1)
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(1000, 8192)
    weight = torch.randn(8192, 8192)
    bias = torch.randn(8192)
    return [x, weight, bias]
"""


# ============================================================================
# 测试函数（CUDA）
# ============================================================================

async def test_graph_plan_cuda():
    """
    GraphPlan CUDA A100 后端测试（真实 LLM 模式）
    返回:
        bool: 测试是否成功
    """
    print("\n" + "="*80)
    print("GraphPlanTask 测试 - CUDA A100 真实 LLM 模式")
    print("="*80)

    # 从配置文件加载配置
    config_file = './python/ai_kernel_generator/experimental/graph_plan/graph_plan_config_cuda.yaml'
    config = load_config(config_path=config_file)

    print("\n配置:")
    print(f"  - 配置文件: {os.path.basename(config_file)}")
    print(f"  - LLM Model: {config.get('agent_model_config', {}).get('graph_plan', 'N/A')}")
    print(f"  - Backend: cuda")
    print(f"  - Arch: a100")
    print(f"  - Framework: torch")
    print(f"  - DSL: triton")

    # 创建设备池（单卡 0）
    device_pool = DevicePool([0])

    # 创建任务
    task_id = str(uuid.uuid4())[:8]
    print(f"\n创建 GraphPlanTask (task_id: {task_id})...")
    task = GraphPlanTask(
        op_name='complex_fusion_cuda',
        task_desc=TASK_DESC_CUDA,
        task_id=task_id,
        backend='cuda',
        arch='a100',
        dsl='triton',
        config=config,
        device_pool=device_pool,
        framework='torch'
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


# ============================================================================
# 测试函数（CPU）
# ============================================================================

async def test_graph_plan_cpu():
    """
    GraphPlan CPU 后端测试（真实 LLM 模式）
    返回:
        bool: 测试是否成功
    """
    print("\n" + "="*80)
    print("GraphPlanTask 测试 - CPU 真实 LLM 模式")
    print("="*80)

    # 从配置文件加载配置
    config_file = './python/ai_kernel_generator/experimental/graph_plan/graph_plan_config_cpu.yaml'
    config = load_config(config_path=config_file)

    print("\n配置:")
    print(f"  - 配置文件: {os.path.basename(config_file)}")
    print(f"  - LLM Model: {config.get('agent_model_config', {}).get('graph_plan', 'N/A')}")
    print(f"  - Backend: cpu")
    print(f"  - Arch: x86_64")
    print(f"  - Framework: torch")
    print(f"  - DSL: cpp")

    # 创建设备池（CPU不需要真实设备）
    device_pool = DevicePool([0])

    # 创建任务
    task_id = str(uuid.uuid4())[:8]
    print(f"\n创建 GraphPlanTask (task_id: {task_id})...")
    task = GraphPlanTask(
        op_name='simple_fusion_cpu',
        task_desc=TASK_DESC_CPU,
        task_id=task_id,
        backend='cpu',
        arch='x86_64',
        dsl='cpp',
        config=config,
        device_pool=device_pool,
        framework='torch'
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


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["ascend", "cuda", "cpu"], default="ascend")
    args = parser.parse_args()

    print("\n" + "#"*80)
    title_map = {
        "ascend": "GraphPlan Ascend910B4 功能测试",
        "cuda": "GraphPlan CUDA A100 功能测试",
        "cpu": "GraphPlan CPU 功能测试"
    }
    title = title_map.get(args.backend, "GraphPlan 功能测试")
    print(f"# {title}")
    print("#"*80)

    if args.backend == "ascend":
        success = asyncio.run(test_graph_plan_ascend())
    elif args.backend == "cuda":
        success = asyncio.run(test_graph_plan_cuda())
    else:  # cpu
        success = asyncio.run(test_graph_plan_cpu())
    
    print("\n" + "#"*80)
    if success:
        print("# ✅ 测试通过")
    else:
        print("# ❌ 测试失败")
    print("#"*80 + "\n")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
