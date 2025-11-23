#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
手动测试 RemoteWorker
需要先在远程 GPU 服务器上启动 Worker Service
"""

import asyncio
import textwrap
import os
from ai_kernel_generator.core.worker.remote_worker import RemoteWorker
from ai_kernel_generator.core.worker.manager import get_worker_manager
from ai_kernel_generator.core.verifier.kernel_verifier import KernelVerifier
from ai_kernel_generator.core.task import Task
from ai_kernel_generator.config.config_validator import load_config
from ai_kernel_generator.utils.environment_check import check_env_for_task


async def test_remote_worker():
    """测试 RemoteWorker 连接到远程 GPU 服务器"""
    
    # 1. 配置远程 Worker URL
    # 如果使用 SSH 隧道，使用 localhost
    # 如果直接访问，使用服务器 IP
    REMOTE_WORKER_URL = os.getenv("WORKER_URL", "http://localhost:9001")
    
    print(f"🔗 连接到远程 Worker: {REMOTE_WORKER_URL}")
    
    # 2. 准备测试数据
    op_name = "relu"
    framework = "torch"
    dsl = "triton_cuda"
    backend = "cuda"
    arch = "a100"
    
    # 读取框架代码
    op_task_file = f"./tests/resources/{op_name}_op/{op_name}_{framework}.py"
    with open(op_task_file, "r", encoding="utf-8") as f:
        op_task_str = textwrap.dedent(f.read())
    
    # 读取 kernel 代码
    kernel_path = f"./tests/resources/{op_name}_op/{op_name}_{dsl}.py"
    with open(kernel_path, "r", encoding="utf-8") as f:
        kernel_code = f.read()
    
    # 3. 创建 RemoteWorker
    remote_worker = RemoteWorker(REMOTE_WORKER_URL)
    
    # 4. 加载配置
    config = load_config(dsl, backend=backend)
    log_dir = os.path.expanduser("~/.aikg/test_logs/remote_worker_manual_test")
    os.makedirs(log_dir, exist_ok=True)
    config['log_dir'] = log_dir
    
    # 5. 创建 KernelVerifier，使用 RemoteWorker
    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=op_task_str,
        task_id="remote_test_001",
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name="ModelNew",
        config=config,
        worker=remote_worker  # 使用 RemoteWorker
    )
    
    # 6. 运行验证
    print("\n✅ 开始远程验证...")
    task_info = {"coder_code": kernel_code}
    success, error_log = await verifier.run(task_info, current_step=0, device_id=0)
    
    if success:
        print(f"✅ 远程验证成功！")
    else:
        print(f"❌ 远程验证失败: {error_log}")
        return False
    
    # 7. 运行 profiling
    print("\n⏱️  开始远程 profiling...")
    profile_settings = {
        "run_times": 10,
        "warmup_times": 2
    }
    result = await verifier.run_profile(task_info, current_step=0, device_id="0", profile_settings=profile_settings)
    
    # 8. 输出结果
    print(f"\n📊 Profiling 结果:")
    print(f"  Base time: {result['base_time']:.2f} us")
    print(f"  Gen time: {result['gen_time']:.2f} us")
    print(f"  Speedup: {result['speedup']:.2f}x")
    
    if result['gen_time'] < float('inf'):
        print(f"\n✅ RemoteWorker 测试成功！")
        return True
    else:
        print(f"\n❌ RemoteWorker profiling 失败")
        return False


async def test_remote_worker_coderonly_workflow():
    """测试完整的 CoderOnly 流程（Designer + Coder + Verifier）通过 RemoteWorker"""
    
    # 1. 配置远程 Worker URL
    REMOTE_WORKER_URL = os.getenv("WORKER_URL", "http://localhost:9001")
    
    print(f"🔗 连接到远程 Worker: {REMOTE_WORKER_URL}")
    
    # 2. 注册 RemoteWorker 到 WorkerManager
    worker_manager = get_worker_manager()
    remote_worker = RemoteWorker(REMOTE_WORKER_URL)
    
    # 注册 worker（backend, arch, capacity）
    await worker_manager.register(
        remote_worker,
        backend="cuda",
        arch="a100",
        capacity=1  # 假设有 1 张卡
    )
    print(f"✅ RemoteWorker 已注册到 WorkerManager")
    
    # 3. 准备测试数据
    framework = "torch"
    dsl = "triton_cuda"
    backend = "cuda"
    arch = "a100"
    
    # 使用简单的 ReLU 任务描述
    op_name = "relu_remote_coderonly"
    task_desc = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)

batch_size = 16
dim = 16384

def get_inputs():
    x = torch.rand(batch_size, dim, device='cuda')
    return [x]

def get_init_inputs():
    return []
"""
    
    # 4. 加载配置
    config = load_config(dsl, backend=backend)
    log_dir = os.path.expanduser("~/.aikg/test_logs/remote_coderonly_test")
    os.makedirs(log_dir, exist_ok=True)
    config['log_dir'] = log_dir
    
    # 检查环境（跳过硬件和DSL软件检查，因为使用RemoteWorker）
    check_env_for_task(framework, backend, dsl, config, skip_hardware_check=True)
    
    # 5. 创建 Task（使用 coder_only_workflow）
    print("\n📝 创建 Task (coder_only_workflow)...")
    task = Task(
        op_name=op_name,
        task_desc=task_desc,
        task_id="remote_coderonly_001",
        dsl=dsl,
        backend=backend,
        arch=arch,
        config=config,
        framework=framework,
        workflow="coder_only_workflow"
        # 注意：不传 device_pool，让 Task 从 WorkerManager 获取 worker
    )
    
    # 6. 运行完整的 coderonly 流程
    print("\n🚀 开始运行完整的 CoderOnly 流程...")
    print("   流程: Designer → Coder → Verifier")
    print("   验证将通过 RemoteWorker 在远程 GPU 服务器上执行")
    print()
    
    op_name_result, success, task_info = await task.run()
    
    # 7. 输出结果
    print("\n" + "=" * 60)
    print("📊 CoderOnly 流程结果")
    print("=" * 60)
    print(f"算子名称: {op_name_result}")
    print(f"执行状态: {'✅ 成功' if success else '❌ 失败'}")
    
    if success:
        # 显示生成的代码
        if 'coder_code' in task_info:
            coder_code = task_info['coder_code']
            print(f"\n📝 生成的代码 (前 500 字符):")
            print("-" * 60)
            print(coder_code[:500] + "..." if len(coder_code) > 500 else coder_code)
            print("-" * 60)
        
        # 显示验证结果
        if 'verifier_result' in task_info:
            verifier_result = task_info['verifier_result']
            print(f"\n✅ 验证结果: {verifier_result}")
        
        # 显示性能结果（如果有）
        if 'profile_res' in task_info and task_info['profile_res']:
            profile_res = task_info['profile_res']
            if 'gen_time' in profile_res and profile_res['gen_time'] < float('inf'):
                print(f"\n⏱️  性能分析结果:")
                print(f"  Base time: {profile_res.get('base_time', 0):.2f} us")
                print(f"  Gen time: {profile_res.get('gen_time', 0):.2f} us")
                print(f"  Speedup: {profile_res.get('speedup', 0):.2f}x")
        
        print("\n✅ 完整的 CoderOnly 流程测试成功！")
        return True
    else:
        print(f"\n❌ CoderOnly 流程失败")
        if 'error' in task_info:
            print(f"错误信息: {task_info['error']}")
        return False


if __name__ == "__main__":
    import sys
    
    print("=" * 60)
    print("RemoteWorker 手动测试")
    print("=" * 60)
    print("\n⚠️  请确保:")
    print("1. 远程 GPU 服务器上已启动 Worker Service (端口 9001)")
    print("2. 如果使用 SSH 隧道，请先运行: ./scripts/server_related/setup_ssh_tunnel.sh")
    print("3. 如果直接访问，设置环境变量: export WORKER_URL=http://YOUR_IP:9001")
    print("4. 默认使用: http://localhost:9001 (通过 SSH 隧道)")
    print("=" * 60)
    
    # 选择测试模式
    if len(sys.argv) > 1:
        test_mode = sys.argv[1].lower()
    else:
        print("\n请选择测试模式:")
        print("1. verify_profile - 测试验证和性能分析（使用预生成代码）")
        print("2. coderonly - 测试完整的 CoderOnly 流程（Designer + Coder + Verifier）")
        print("\n使用方法:")
        print("  python test_remote_worker_manual.py verify_profile")
        print("  python test_remote_worker_manual.py coderonly")
        print("\n默认运行: verify_profile")
        test_mode = "verify_profile"
    
    # 运行对应的测试
    if test_mode == "coderonly":
        print("\n" + "=" * 60)
        print("运行: 完整的 CoderOnly 流程测试")
        print("=" * 60)
        result = asyncio.run(test_remote_worker_coderonly_workflow())
    else:
        print("\n" + "=" * 60)
        print("运行: 验证和性能分析测试")
        print("=" * 60)
        result = asyncio.run(test_remote_worker())
    
    if result:
        print("\n🎉 所有测试通过！")
        exit(0)
    else:
        print("\n❌ 测试失败")
        exit(1)

