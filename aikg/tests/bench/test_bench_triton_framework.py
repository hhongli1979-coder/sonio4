import os
import pytest
from ai_kernel_generator.core.task import Task
from ai_kernel_generator.core.async_pool.task_pool import TaskPool
from ai_kernel_generator.core.async_pool.device_pool import DevicePool
from ..utils import (
    get_kernelbench_op_name, get_kernelbench_task_desc, add_op_prefix,
    generate_beautiful_test_report
)
from ai_kernel_generator.config.config_validator import load_config
from ai_kernel_generator.utils.environment_check import check_env_for_task

def get_op_name():
    return "aikg_triton_relu"

def get_task_desc():
    with open("triton_task.py", "r", encoding="utf-8") as f:
        return f.read()


async def test_bench_triton_framework_cuda():
    """测试triton作为framework的支持"""
    framework = "triton"  # 使用triton作为framework
    dsl = "triton"        # 生成triton代码
    backend = "cuda"
    arch = "a100"
    task_pool = TaskPool(1)
    device_pool = DevicePool([1])
    config = load_config(config_path="./python/ai_kernel_generator/config/vllm_triton_coderonly_config.yaml")

    check_env_for_task(framework, backend, dsl, config)

    task_desc = get_task_desc()
    op_name = get_op_name()

    task = Task(
        op_name=op_name,
        task_desc=task_desc,
        task_id="1",
        dsl=dsl,
        backend=backend,
        arch=arch,
        config=config,
        device_pool=device_pool,
        framework=framework,
        workflow="coder_only_workflow"
    )
    task_pool.create_task(task.run)

    results = await task_pool.wait_all()

    report_stats = generate_beautiful_test_report(
        results, config, framework, dsl, backend, arch
    )

    print(f"\n🎯 Triton Framework 测试结果:")
    print(f"   Framework: {framework}")
    print(f"   DSL: {dsl}")
    print(f"   Backend: {backend}")
    print(f"   Arch: {arch}")
    print(f"   通过率: {report_stats['pass_rate']:.2%}")
