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

# Case 1: 基础融合 - Elementwise + Matmul + Reduction
TASK_DESC_ASCEND_CASE1 = """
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
"""

# Case 2: LayerNorm + Linear + GELU (Transformer FFN 风格)
TASK_DESC_ASCEND_CASE2 = """
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, weight, gamma, beta):
        # LayerNorm
        mean = torch.mean(x, dim=-1, keepdim=True)
        var = torch.var(x, dim=-1, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + 1e-5)
        x_scaled = x_norm * gamma + beta
        # Linear + GELU
        linear_out = torch.matmul(x_scaled, weight)
        gelu_out = linear_out * 0.5 * (1.0 + torch.tanh(0.797885 * (linear_out + 0.044715 * torch.pow(linear_out, 3))))
        return gelu_out

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(512, 4096)
    weight = torch.randn(4096, 4096)
    gamma = torch.randn(4096)
    beta = torch.randn(4096)
    return [x, weight, gamma, beta]
"""

# Case 3: Attention Score 计算 (Q@K^T + Softmax + Mask)
TASK_DESC_ASCEND_CASE3 = """
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, query, key, mask):
        # Q @ K^T
        scores = torch.matmul(query, key.transpose(-2, -1))
        # Scale
        scaled_scores = scores / 8.0
        # Apply mask
        masked_scores = scaled_scores + mask * -1e9
        # Softmax
        attn_weights = torch.softmax(masked_scores, dim=-1)
        return attn_weights

def get_init_inputs():
    return []

def get_inputs():
    query = torch.randn(32, 16, 512, 64)  # [batch, heads, seq, dim]
    key = torch.randn(32, 16, 512, 64)
    mask = torch.randint(0, 2, (32, 1, 1, 512)).float()
    return [query, key, mask]
"""

# Case 4: Residual + BatchNorm + ReLU
TASK_DESC_ASCEND_CASE4 = """
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, weight, gamma, beta, residual):
        # Linear
        out = torch.matmul(x, weight)
        # Add residual
        out = out + residual
        # BatchNorm (simplified)
        mean = torch.mean(out, dim=0, keepdim=True)
        var = torch.var(out, dim=0, keepdim=True)
        out_norm = (out - mean) / torch.sqrt(var + 1e-5)
        out_scaled = out_norm * gamma + beta
        # ReLU
        output = torch.relu(out_scaled)
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(1024, 2048)
    weight = torch.randn(2048, 2048)
    gamma = torch.randn(2048)
    beta = torch.randn(2048)
    residual = torch.randn(1024, 2048)
    return [x, weight, gamma, beta, residual]
"""

# Case 5: SwiGLU 激活函数 (常用于 LLaMA)
TASK_DESC_ASCEND_CASE5 = """
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, w_gate, w_up):
        # SwiGLU: (x @ w_gate).silu() * (x @ w_up)
        gate = torch.matmul(x, w_gate)
        up = torch.matmul(x, w_up)
        # SiLU activation
        silu_gate = gate * torch.sigmoid(gate)
        # Element-wise multiply
        output = silu_gate * up
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(2048, 4096)
    w_gate = torch.randn(4096, 11008)
    w_up = torch.randn(4096, 11008)
    return [x, w_gate, w_up]
"""

# Case 6: RMSNorm + QKV Projection
TASK_DESC_ASCEND_CASE6 = """
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, w_qkv, gamma):
        # RMSNorm
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)
        x_norm = x / rms
        x_scaled = x_norm * gamma
        # QKV projection
        qkv = torch.matmul(x_scaled, w_qkv)
        return qkv

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(1024, 4096)
    w_qkv = torch.randn(4096, 12288)  # 3 * hidden_dim for Q, K, V
    gamma = torch.randn(4096)
    return [x, w_qkv, gamma]
"""

# Case 7: 复杂 Elementwise 链 (Dropout 模拟)
TASK_DESC_ASCEND_CASE7 = """
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, weight, mask, scale):
        # Linear
        out = torch.matmul(x, weight)
        # Dropout (用 mask 模拟)
        out = out * mask * scale
        # GELU approximation
        out = out * 0.5 * (1.0 + torch.tanh(0.797885 * (out + 0.044715 * torch.pow(out, 3))))
        # LayerScale
        out = out * 0.1
        # Final reduction
        output = torch.mean(out, dim=-1)
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(512, 2048)
    weight = torch.randn(2048, 2048)
    mask = torch.randint(0, 2, (512, 2048)).float()
    scale = torch.tensor(1.25)
    return [x, weight, mask, scale]
"""

# Case 8: Fused MLP Block (两层 Linear + 激活)
TASK_DESC_ASCEND_CASE8 = """
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, w1, b1, w2, b2):
        # First layer: Linear + ReLU
        h1 = torch.matmul(x, w1) + b1
        h1_act = torch.relu(h1)
        # Second layer: Linear + ReLU
        h2 = torch.matmul(h1_act, w2) + b2
        h2_act = torch.relu(h2)
        # Mean pooling
        output = torch.mean(h2_act, dim=1)
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(256, 512, 1024)
    w1 = torch.randn(1024, 4096)
    b1 = torch.randn(4096)
    w2 = torch.randn(4096, 1024)
    b2 = torch.randn(1024)
    return [x, w1, b1, w2, b2]
"""

# 默认使用 Case 1
TASK_DESC_ASCEND = TASK_DESC_ASCEND_CASE1


# ============================================================================
# 测试函数
# ============================================================================

async def test_graph_plan_ascend(case_num=1):
    """
    GraphPlan Ascend910B4 后端测试
    测试复杂多算子组合的优化能力
    
    Args:
        case_num: 测试用例编号 (1-8)
    
    Returns:
        bool: 测试是否成功
    """
    # 选择测试用例
    case_map = {
        1: ("基础融合 - Elementwise + Matmul + Reduction", TASK_DESC_ASCEND_CASE1),
        2: ("LayerNorm + Linear + GELU", TASK_DESC_ASCEND_CASE2),
        3: ("Attention Score 计算", TASK_DESC_ASCEND_CASE3),
        4: ("Residual + BatchNorm + ReLU", TASK_DESC_ASCEND_CASE4),
        5: ("SwiGLU 激活函数", TASK_DESC_ASCEND_CASE5),
        6: ("RMSNorm + QKV Projection", TASK_DESC_ASCEND_CASE6),
        7: ("复杂 Elementwise 链", TASK_DESC_ASCEND_CASE7),
        8: ("Fused MLP Block", TASK_DESC_ASCEND_CASE8),
    }
    
    if case_num not in case_map:
        print(f"❌ 无效的测试用例编号: {case_num}")
        return False
    
    case_name, task_desc = case_map[case_num]
    
    print("\n" + "="*80)
    print(f"GraphPlanTask 测试 - Ascend910B4 真实 LLM 模式 [Case {case_num}]")
    print(f"测试场景: {case_name}")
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
        op_name=f'fusion_case{case_num}_ascend',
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
        output = torch.sum(t6, dim=-1)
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
        output = torch.sum(t6, dim=-1)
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
    parser = argparse.ArgumentParser(description='GraphPlan 功能测试')
    parser.add_argument("--backend", choices=["ascend", "cuda", "cpu"], default="ascend",
                        help="选择后端 (默认: ascend)")
    parser.add_argument("--case", type=int, default=1,
                        help="Ascend 测试用例编号 1-8 (默认: 1)")
    parser.add_argument("--all-cases", action="store_true",
                        help="运行所有 Ascend 测试用例")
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
        if args.all_cases:
            # 运行所有测试用例
            print("\n运行所有 8 个测试用例...")
            results = []
            for case_num in range(1, 9):
                success = asyncio.run(test_graph_plan_ascend(case_num))
                results.append((case_num, success))
            
            # 汇总结果
            print("\n" + "#"*80)
            print("# 测试结果汇总")
            print("#"*80)
            for case_num, success in results:
                status = "✅ 通过" if success else "❌ 失败"
                print(f"# Case {case_num}: {status}")
            
            all_success = all(success for _, success in results)
            print("#"*80)
            if all_success:
                print("# ✅ 所有测试通过")
            else:
                print("# ❌ 部分测试失败")
            print("#"*80 + "\n")
            return 0 if all_success else 1
        else:
            # 运行单个测试用例
            success = asyncio.run(test_graph_plan_ascend(args.case))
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
