#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd

"""
GraphPlan 功能测试
测试 GraphPlanAgent 和 GraphPlanTask 的完整流程
"""

import asyncio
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
# 不同后端的 task_desc 定义
# ============================================================================

TASK_DESC_CPU = """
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

TASK_DESC_CUDA = """
import torch

class Model(torch.nn.Module):
    '''简单的elementwise操作，适合融合优化（CUDA A100）'''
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

TASK_DESC_ASCEND = """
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


# ============================================================================
# 后端配置映射
# ============================================================================

BACKEND_CONFIGS = {
    'cpu': {
        'config_file': './python/ai_kernel_generator/experimental/graph_plan/graph_plan_config_cpu.yaml',
        'backend': 'cpu',
        'arch': 'x86_64',
        'dsl': 'cpp',
        'framework': 'torch',
        'op_name': 'elemwise_fusion_test',
        'task_desc': TASK_DESC_CPU,
        'test_name': 'CPU 真实 LLM 模式',
    },
    'cuda': {
        'config_file': './python/ai_kernel_generator/experimental/graph_plan/graph_plan_config_cuda.yaml',
        'backend': 'cuda',
        'arch': 'a100',
        'dsl': 'triton',
        'framework': 'torch',
        'op_name': 'elemwise_fusion_cuda',
        'task_desc': TASK_DESC_CUDA,
        'test_name': 'CUDA A100 真实 LLM 模式',
    },
    'ascend': {
        'config_file': './python/ai_kernel_generator/experimental/graph_plan/graph_plan_config_ascend.yaml',
        'backend': 'ascend',
        'arch': 'ascend910b4',
        'dsl': 'triton',
        'framework': 'torch',
        'op_name': 'elemwise_fusion_ascend',
        'task_desc': TASK_DESC_ASCEND,
        'test_name': 'Ascend910B4 真实 LLM 模式',
    },
}


# ============================================================================
# 通用测试函数
# ============================================================================

async def run_graph_plan_test(backend_key: str):
    """
    通用的 GraphPlan 测试函数
    
    Args:
        backend_key: 后端类型 ('cpu', 'cuda', 'ascend')
    
    Returns:
        bool: 测试是否成功
    """
    if backend_key not in BACKEND_CONFIGS:
        raise ValueError(f"不支持的后端: {backend_key}")
    
    cfg = BACKEND_CONFIGS[backend_key]
    
    print("\n" + "="*80)
    print(f"GraphPlanTask 测试 - {cfg['test_name']}")
    print("="*80)
    
    # 从配置文件加载配置（标准流程）
    config = load_config(config_path=cfg['config_file'])
    
    print("\n配置:")
    print(f"  - 配置文件: {os.path.basename(cfg['config_file'])}")
    print(f"  - 使用真实 LLM: {not config.get('graph_plan', {}).get('use_mock_llm', False)}")
    print(f"  - LLM Model: {config.get('agent_model_config', {}).get('graph_plan', 'N/A')}")
    print(f"  - Backend: {cfg['backend']}")
    print(f"  - Arch: {cfg['arch']}")
    print(f"  - Framework: {cfg['framework']}")
    print(f"  - DSL: {cfg['dsl']}")

    # 创建设备池
    device_pool = DevicePool([0])

    # 创建任务（使用短UUID生成唯一ID）
    task_id = str(uuid.uuid4())[:8]
    print(f"\n创建 GraphPlanTask (task_id: {task_id})...")
    task = GraphPlanTask(
        op_name=cfg['op_name'],
        task_desc=cfg['task_desc'],
        task_id=task_id,
        backend=cfg['backend'],
        arch=cfg['arch'],
        dsl=cfg['dsl'],
        config=config,
        device_pool=device_pool,
        framework=cfg['framework']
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


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='GraphPlan 功能测试')
    parser.add_argument('--backend', type=str, default='cpu', 
                       choices=['cpu', 'cuda', 'ascend'],
                       help='测试后端: cpu, cuda 或 ascend (默认: cpu)')
    args = parser.parse_args()
    
    print("\n" + "#"*80)
    print("# GraphPlan 功能测试")
    print("#"*80)
    
    success = asyncio.run(run_graph_plan_test(args.backend))
    
    print("\n" + "#"*80)
    if success:
        print("# ✅ 测试通过")
    else:
        print("# ❌ 测试失败")
    print("#"*80 + "\n")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
