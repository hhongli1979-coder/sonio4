#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
完整的 Client-Server-Worker 端到端测试

架构：
  Mac (Client) --> SSH Tunnel --> GPU Server (Server + Worker Service) --> GPU
"""

import os
import sys
import time
import argparse
from ai_kernel_generator.client.aikg_client import AIKGClient


def get_task_desc():
    """获取测试任务描述"""
    return '''
import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs a ReLU activation.
    """
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies ReLU activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with ReLU applied, same shape as input.
        """
        return torch.relu(x)

batch_size = 16
dim = 16384

def get_inputs():
    x = torch.rand(batch_size, dim, device='cuda')
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed
'''


def test_single_job(client: AIKGClient):
    """测试单个 job（coderonly 流程）"""
    print("\n" + "=" * 60)
    print("测试 1: Single Job (CoderOnly 流程)")
    print("=" * 60)
    
    op_name = "relu_client_test"
    task_desc = get_task_desc()
    
    print(f"📝 提交 Job: {op_name}")
    print(f"   类型: single (coder_only_workflow)")
    print(f"   后端: cuda/a100/triton_cuda")
    
    # 提交 job
    job_id = client.submit_job(
        op_name=op_name,
        task_desc=task_desc,
        job_type="single",
        backend="cuda",
        arch="a100",
        dsl="triton_cuda",
        framework="torch",
        workflow="coder_only_workflow"
    )
    
    print(f"✅ Job 已提交: {job_id}")
    
    # 等待完成
    print(f"\n⏳ 等待 Job 完成...")
    status = client.wait_for_completion(job_id, interval=5, timeout=1800)  # 30分钟超时
    
    # 显示结果
    print(f"\n📊 Job 结果:")
    print(f"   状态: {status.get('status')}")
    print(f"   类型: {status.get('job_type')}")
    
    if status.get('status') == 'completed':
        result = status.get('result')
        if isinstance(result, bool):
            print(f"   结果: {'✅ 成功' if result else '❌ 失败'}")
        else:
            print(f"   结果: {result}")
        return True
    else:
        error = status.get('error', 'Unknown error')
        print(f"   ❌ 失败: {error}")
        return False


def test_evolve_job(client: AIKGClient):
    """测试 Evolve job"""
    print("\n" + "=" * 60)
    print("测试 2: Evolve Job")
    print("=" * 60)
    
    op_name = "relu_evolve_client_test"
    task_desc = get_task_desc()
    
    print(f"📝 提交 Job: {op_name}")
    print(f"   类型: evolve")
    print(f"   后端: cuda/a100/triton_cuda")
    print(f"   参数: max_rounds=2, parallel_num=2")
    
    # 提交 job
    job_id = client.submit_job(
        op_name=op_name,
        task_desc=task_desc,
        job_type="evolve",
        backend="cuda",
        arch="a100",
        dsl="triton_cuda",
        framework="torch",
        max_rounds=2,
        parallel_num=2,
        num_islands=1,
        migration_interval=0,
        elite_size=0,
        parent_selection_prob=0.5
    )
    
    print(f"✅ Job 已提交: {job_id}")
    
    # 等待完成
    print(f"\n⏳ 等待 Evolve Job 完成...")
    print(f"   这可能需要较长时间（包含 LLM 调用和多次验证）...")
    status = client.wait_for_completion(job_id, interval=10, timeout=3600)  # 1小时超时
    
    # 显示结果
    print(f"\n📊 Evolve Job 结果:")
    print(f"   状态: {status.get('status')}")
    print(f"   类型: {status.get('job_type')}")
    
    if status.get('status') == 'completed':
        result = status.get('result')
        if isinstance(result, dict):
            print(f"   ✅ Evolve 完成")
            print(f"   结果详情: {result}")
        else:
            print(f"   结果: {result}")
        return True
    else:
        error = status.get('error', 'Unknown error')
        print(f"   ❌ 失败: {error}")
        return False


def check_server_and_workers(client: AIKGClient):
    """检查 Server 和 Worker 状态"""
    print("\n" + "=" * 60)
    print("检查 Server 和 Worker 状态")
    print("=" * 60)
    
    try:
        # 检查 Worker 状态
        workers = client.get_workers_status()
        print(f"\n📋 已注册的 Workers: {len(workers)}")
        for i, worker in enumerate(workers, 1):
            print(f"   Worker {i}:")
            print(f"     Backend: {worker.get('backend')}")
            print(f"     Arch: {worker.get('arch')}")
            print(f"     Load: {worker.get('load')}/{worker.get('capacity')}")
            print(f"     Tags: {worker.get('tags', [])}")
        
        if len(workers) == 0:
            print("   ⚠️  没有注册的 Worker！")
            print("   💡 提示: 需要在 Server 上注册 Worker Service")
            print("   💡 方法: 使用 /api/v1/workers/register API 或启动时自动注册")
            return False
        
        return True
    except Exception as e:
        print(f"   ❌ 检查失败: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Client-Server-Worker 端到端测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用默认 Server URL (通过 SSH 隧道)
  python test_client_server_worker_e2e.py
  
  # 指定 Server URL
  python test_client_server_worker_e2e.py --server-url http://localhost:8000
  
  # 只运行 single job 测试
  python test_client_server_worker_e2e.py --test single
  
  # 只运行 evolve job 测试
  python test_client_server_worker_e2e.py --test evolve
        """
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=None,
        help="AIKG Server 的 URL。也可通过环境变量 SERVER_URL 设置。默认: http://localhost:8000"
    )
    parser.add_argument(
        "--test",
        choices=["single", "evolve", "all"],
        default="all",
        help="选择要运行的测试: single, evolve, 或 all (默认)"
    )
    
    args = parser.parse_args()
    
    # 获取 Server URL
    server_url = args.server_url or os.getenv("SERVER_URL", "http://localhost:8000")
    
    print("=" * 60)
    print("Client-Server-Worker 端到端测试")
    print("=" * 60)
    print(f"\n🔗 Server URL: {server_url}")
    print("\n⚠️  前置条件:")
    print("1. GPU 服务器上已启动 AIKG Server (端口 8000)")
    print("2. GPU 服务器上已启动 Worker Service (端口 9001)")
    print("3. Server 已注册 Worker Service")
    print("4. 如果使用 SSH 隧道，确保隧道已建立")
    print("=" * 60)
    
    # 创建 Client
    try:
        client = AIKGClient(server_url)
        print(f"\n✅ 成功连接到 Server: {server_url}")
    except Exception as e:
        print(f"\n❌ 连接 Server 失败: {e}")
        print("\n💡 提示:")
        print("   - 确认 Server 正在运行")
        print("   - 确认 SSH 隧道已建立（如果使用）")
        print("   - 测试: curl http://localhost:8000/docs")
        sys.exit(1)
    
    # 检查 Server 和 Worker 状态
    if not check_server_and_workers(client):
        print("\n⚠️  Worker 未注册，但继续测试...")
        print("   （如果测试失败，请先注册 Worker）")
    
    # 运行测试
    results = []
    
    if args.test in ["single", "all"]:
        try:
            result = test_single_job(client)
            results.append(("Single Job", result))
        except Exception as e:
            print(f"\n❌ Single Job 测试异常: {e}")
            import traceback
            traceback.print_exc()
            results.append(("Single Job", False))
    
    if args.test in ["evolve", "all"]:
        try:
            result = test_evolve_job(client)
            results.append(("Evolve Job", result))
        except Exception as e:
            print(f"\n❌ Evolve Job 测试异常: {e}")
            import traceback
            traceback.print_exc()
            results.append(("Evolve Job", False))
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    for test_name, success in results:
        status = "✅ 通过" if success else "❌ 失败"
        print(f"  {test_name}: {status}")
    
    all_passed = all(result for _, result in results)
    if all_passed:
        print("\n🎉 所有测试通过！")
        sys.exit(0)
    else:
        print("\n❌ 部分测试失败")
        sys.exit(1)


if __name__ == "__main__":
    main()

