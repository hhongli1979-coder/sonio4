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
Triton-CUDA到Triton-Ascend转换工具模块

提供完整的工具链用于将Triton-CUDA算子转换为Triton-Ascend算子：
1. GPU侧：生成参考数据（固定seed=0）
2. 数据传输：支持SCP自动传输
3. NPU侧：使用AIKG进行自动转换，并通过参考数据验证
4. 批量处理：支持目录扫描和批量转换

使用示例：
    from ai_kernel_generator.utils.cuda_to_ascend_utils import (
        run_cuda_pipeline, run_npu_pipeline
    )
    
    # GPU侧生成参考数据
    success = run_cuda_pipeline("kernel.py", "my_op", "~/output")
    
    # NPU侧执行转换
    success = await run_npu_pipeline("my_op", "~/output", 
                                     config_path="config.yaml")
"""

import os
import sys
import subprocess
from pathlib import Path

from ai_kernel_generator import get_project_root


def get_device_id(default=0):
    """
    统一获取设备ID
    
    从环境变量DEVICE_ID读取设备ID，如果未设置则使用默认值。
    
    Args:
        default: 默认设备ID，默认为0
        
    Returns:
        int: 设备ID
    """
    return int(os.getenv("DEVICE_ID", default))


# ==================== GPU侧：参考数据生成 ====================

def generate_reference(module_file: str, op_name: str, output_dir: str = "~/triton_cuda_output"):
    """
    生成CUDA参考数据
    
    在GPU上运行Triton-CUDA算子，生成参考输出数据用于后续验证。
    使用固定随机种子（seed=0）确保可复现性。
    
    Args:
        module_file: 算子模块文件路径 (包含Model类、get_inputs和get_init_inputs函数)
        op_name: 算子名称
        output_dir: 输出目录，默认为 ~/triton_cuda_output
        
    Raises:
        RuntimeError: 如果CUDA不可用
        
    生成文件:
        {output_dir}/{op_name}/{op_name}.pt - 参考数据
        {output_dir}/{op_name}/{op_name}_triton_cuda.py - 原始代码
    """
    # 检查CUDA
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用，请在GPU机器上运行")
    
    # 加载模块
    module_path = Path(module_file).resolve()
    sys.path.insert(0, str(module_path.parent))
    module_name = module_path.stem
    
    import importlib.util
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    # 获取Model和get_inputs
    Model = module.Model
    get_inputs = module.get_inputs
    get_init_inputs = getattr(module, 'get_init_inputs', lambda: [])
    
    # 固定随机种子为0
    torch.manual_seed(0)
    
    print(f"[INFO] 生成参考数据: {op_name}")
    print(f"[INFO] 随机种子: 0")
    
    # 创建模型并移到GPU
    device = torch.device("cuda")
    init_params = get_init_inputs()
    model = Model(*init_params).to(device)
    
    # 生成输入
    torch.manual_seed(0)
    inputs = get_inputs()
    
    # 移到GPU
    inputs_gpu = [x.to(device) if isinstance(x, torch.Tensor) else x for x in inputs]
    
    # 运行模型
    with torch.no_grad():
        outputs = model(*inputs_gpu)
    
    # 确保outputs是列表
    if not isinstance(outputs, (list, tuple)):
        outputs = [outputs]
    
    # 移回CPU保存
    outputs_cpu = [x.cpu() if isinstance(x, torch.Tensor) else x for x in outputs]
    
    # 保存
    output_dir = Path(output_dir).expanduser() / op_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{op_name}.pt"
    
    torch.save({
        'op_name': op_name,
        'seed': 0,
        'outputs': outputs_cpu,
        'output_shapes': [x.shape if isinstance(x, torch.Tensor) else None for x in outputs_cpu],
    }, output_file)
    
    # 同时保存原始triton-cuda文件
    import shutil
    triton_cuda_file = output_dir / f"{op_name}_triton_cuda.py"
    shutil.copy(module_path, triton_cuda_file)
    
    print(f"[INFO] 参考数据已保存: {output_file}")
    print(f"[INFO] Triton-CUDA文件已保存: {triton_cuda_file}")
    print(f"[INFO] 输出数量: {len(outputs_cpu)}")
    for i, out in enumerate(outputs_cpu):
        if isinstance(out, torch.Tensor):
            print(f"  输出[{i}]: shape={out.shape}, dtype={out.dtype}")


# ==================== 环境检测 ====================

def check_cuda_available():
    """
    检查是否在CUDA环境
    
    Returns:
        bool: 如果CUDA可用返回True，否则返回False
    """
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def check_npu_available():
    """
    检查是否在NPU环境
    
    通过执行npu-smi命令检测NPU是否可用。
    
    Returns:
        bool: 如果NPU可用返回True，否则返回False
    """
    try:
        result = subprocess.run(['npu-smi', 'info'], 
                              capture_output=True, 
                              timeout=5)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


# ==================== 辅助函数 ====================

def extract_op_name(file_path):
    """
    从文件路径提取算子名称
    
    Args:
        file_path: 文件路径
        
    Returns:
        str: 算子名称，格式为 aikg_{文件名}
    """
    filename = Path(file_path).stem
    return f"aikg_{filename}"


def scp_transfer_data(output_dir, target, password=None):
    """
    SCP传输数据
    
    Args:
        output_dir: 输出目录
        target: SCP目标地址
        password: SSH密码（可选）
        
    Returns:
        bool: 是否成功
    """
    print(f"\n[Step 2] 传输数据到NPU机器")
    print(f"  目标: {target}")
    
    ref_dir = Path(output_dir).expanduser()
    
    if password:
        # 使用sshpass（需要安装）
        scp_cmd = ["sshpass", "-p", password, "scp", "-r", str(ref_dir), target]
    else:
        # 使用SSH密钥
        scp_cmd = ["scp", "-r", str(ref_dir), target]
    
    try:
        subprocess.run(scp_cmd, check=True, capture_output=True, text=True, timeout=300)
        print("[SUCCESS] 数据传输完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[WARN] SCP命令执行失败: {e}")
        print("[INFO] 请手动传输:")
        print(f"  scp -r {ref_dir} {target}")
        return False
    except subprocess.TimeoutExpired:
        print("[WARN] SCP传输超时（300秒）")
        print("[INFO] 请手动传输:")
        print(f"  scp -r {ref_dir} {target}")
        return False
    except FileNotFoundError:
        print("[WARN] 未找到scp命令，请确保已安装")
        print("[INFO] 请手动传输:")
        print(f"  scp -r {ref_dir} {target}")
        return False


# ==================== GPU侧流程 ====================

def run_cuda_pipeline(triton_cuda_file, op_name, output_dir, use_scp=False, scp_target=None, scp_password=None):
    """
    运行CUDA侧流程：生成参考数据
    
    Args:
        triton_cuda_file: Triton-CUDA文件路径
        op_name: 算子名称
        output_dir: 输出目录
        use_scp: 是否使用SCP传输
        scp_target: SCP目标地址
        scp_password: SCP密码
        
    Returns:
        bool: 是否成功
    """
    print("\n" + "="*60)
    print("CUDA环境检测成功 - 执行数据生成流程")
    print("="*60)
    
    # 使用绝对路径
    triton_file_path = Path(triton_cuda_file).expanduser().resolve()
    
    if not triton_file_path.exists():
        print(f"[ERROR] Triton-CUDA文件不存在: {triton_file_path}")
        return False
    
    # 生成参考数据
    print(f"\n[Step 1] 生成CUDA参考数据")
    print(f"  文件: {triton_file_path}")
    print(f"  算子: {op_name}")
    
    try:
        generate_reference(str(triton_file_path), op_name, output_dir)
        print("[SUCCESS] 参考数据生成完成")
    except Exception as e:
        print(f"[ERROR] 参考数据生成失败: {e}")
        return False
    
    # SCP传输（独立模块，失败不阻塞）
    if use_scp and scp_target:
        scp_transfer_data(output_dir, scp_target, scp_password)
    else:
        print(f"\n[INFO] 请手动传输数据到NPU机器:")
        ref_dir = Path(output_dir).expanduser()
        print(f"  scp -r {ref_dir} user@npu-machine:~/")
    
    return True


# ==================== NPU侧流程 ====================

async def run_npu_pipeline(op_name, reference_dir, dsl="triton_ascend", backend="ascend", 
                          arch="ascend910b4", framework="torch", workflow="default_workflow", 
                          config_path=None, device_ids=None):
    """
    运行NPU侧流程：AIKG转换
    
    Args:
        op_name: 算子名称（如果为None，则扫描所有）
        reference_dir: 参考数据目录
        dsl: AIKG配置（DSL类型，用于选择默认配置）
        backend: 后端
        arch: 架构
        framework: 框架
        workflow: 工作流
        config_path: 自定义配置文件路径，如果为None则使用默认配置
        device_ids: 设备ID列表，如果为None则从环境变量DEVICE_ID获取单个设备(默认为0)
                   可以是单个设备[0]或多个设备[0,1,2,3]用于并行处理
        
    Returns:
        bool: 是否成功
    """
    from ai_kernel_generator.core.async_pool.task_pool import TaskPool
    from ai_kernel_generator.core.async_pool.device_pool import DevicePool
    
    # 获取设备ID列表
    if device_ids is None:
        # 从环境变量获取单个设备ID
        device_ids = [get_device_id()]
    elif isinstance(device_ids, int):
        # 如果传入的是单个整数，转换为列表
        device_ids = [device_ids]
    
    print("\n" + "="*60)
    print("NPU环境检测成功 - 执行AIKG转换流程")
    print("="*60)
    print(f"[INFO] 使用设备列表: {device_ids}")
    
    # 检查参考数据目录
    ref_dir = Path(reference_dir).expanduser()
    
    if not ref_dir.exists():
        print(f"[ERROR] 参考数据目录不存在: {ref_dir}")
        print("[INFO] 请先在GPU机器上生成参考数据并传输")
        return False
    
    # 如果指定了op_name，检查对应文件
    if op_name:
        op_dir = ref_dir / op_name
        ref_file = op_dir / f"{op_name}.pt"
        triton_cuda_saved = op_dir / f"{op_name}_triton_cuda.py"
        
        if not ref_file.exists():
            print(f"[ERROR] 参考数据文件不存在: {ref_file}")
            print("[INFO] 请先在GPU机器上生成参考数据并传输")
            return False
        
        if not triton_cuda_saved.exists():
            print(f"[WARN] Triton-CUDA文件不存在: {triton_cuda_saved}")
        else:
            print(f"[INFO] 找到Triton-CUDA文件: {triton_cuda_saved}")
        
        print(f"[INFO] 找到参考数据: {ref_file}")
        op_names = [op_name]
    else:
        # 扫描reference_dir下的所有算子文件夹
        print(f"[INFO] 扫描参考数据目录: {ref_dir}")
        op_names = []
        for item in ref_dir.iterdir():
            if item.is_dir():
                pt_file = item / f"{item.name}.pt"
                if pt_file.exists():
                    op_names.append(item.name)
                    print(f"  - 找到算子: {item.name}")
        
        if not op_names:
            print(f"[ERROR] 未找到任何参考数据文件")
            print(f"[INFO] 请确保参考数据目录包含格式为 {{op_name}}/{{op_name}}.pt 的文件")
            return False
        
        print(f"[INFO] 共找到 {len(op_names)} 个算子")
    
    # 创建任务池和设备池
    task_pool = TaskPool()
    device_pool = DevicePool(device_ids)
    
    # 对每个算子创建异步任务
    for idx, current_op_name in enumerate(op_names):
        print(f"\n[INFO] 创建任务 {idx + 1}/{len(op_names)}: {current_op_name}")
        task_pool.create_task(
            run_single_op_conversion,
            current_op_name, reference_dir, dsl, backend, arch, framework, 
            workflow, config_path, device_pool
        )
    
    # 等待所有任务完成
    print(f"\n[INFO] 开始执行 {len(op_names)} 个转换任务...")
    results = await task_pool.wait_all()
    
    # 处理结果
    all_success = True
    success_count = 0
    for idx, (op_name_result, success, task_info) in enumerate(results):
        if success:
            success_count += 1
            print(f"\n[SUCCESS] 任务 {idx + 1}/{len(results)}: {op_name_result} 转换成功")
        else:
            all_success = False
            print(f"\n[ERROR] 任务 {idx + 1}/{len(results)}: {op_name_result} 转换失败")
    
    # 打印总结
    print("\n" + "="*60)
    print(f"转换完成: {success_count}/{len(results)} 成功")
    print("="*60)
    
    return all_success


async def run_single_op_conversion(op_name, reference_dir, dsl, backend, arch, framework, 
                                   workflow, config_path, device_pool):
    """
    运行单个算子的转换
    
    Args:
        op_name: 算子名称
        reference_dir: 参考数据目录
        dsl: AIKG配置（DSL类型，用于选择默认配置）
        backend: 后端
        arch: 架构
        framework: 框架
        workflow: 工作流
        config_path: 自定义配置文件路径，如果为None则使用默认配置
        device_pool: 设备池对象
        
    Returns:
        Tuple[str, bool, dict]: (算子名称, 是否成功, 任务信息)
    """
    # 使用项目根目录函数
    aikg_root = Path(get_project_root())
    project_root = aikg_root.parent.parent
    
    ref_dir = Path(reference_dir).expanduser()
    ref_file = ref_dir / op_name / f"{op_name}.pt"
    triton_cuda_saved = ref_dir / op_name / f"{op_name}_triton_cuda.py"
    
    from ai_kernel_generator.core.task import Task
    from ai_kernel_generator.config.config_validator import load_config
    
    try:
        # 加载配置
        print(f"\n{'='*60}")
        print(f"处理算子: {op_name}")
        print(f"{'='*60}")
        print(f"[Step 1] 加载AIKG配置")
        config = load_config(config_path=config_path, dsl=dsl, backend=backend)
        
        # 启用参考数据模式
        config['use_reference_data'] = True
        config['reference_dir'] = str(ref_dir)
        
        print(f"  参考数据目录: {reference_dir}")
        print(f"  参考数据文件: {ref_file}")
        print(f"  参考数据模式: 已启用")
        
        # 读取保存的Triton-CUDA代码作为任务描述
        if triton_cuda_saved.exists():
            with open(triton_cuda_saved, 'r', encoding='utf-8') as f:
                task_desc = f.read()
            print(f"  Triton-CUDA代码已加载")
        else:
            error_msg = f"未找到Triton-CUDA文件: {triton_cuda_saved}"
            print(f"[ERROR] {error_msg}")
            return op_name, False, {'verifier_error': error_msg}
        
        # 创建任务
        print(f"\n[Step 2] 创建AIKG转换任务")
        print(f"  算子: {op_name}")
        print(f"  DSL: {dsl}")
        print(f"  架构: {arch}")
        
        task = Task(
            op_name=op_name,
            task_desc=task_desc,
            task_id=f"convert_{op_name}",
            dsl=dsl,
            backend=backend,
            arch=arch,
            framework=framework,
            config=config,
            device_pool=device_pool,
            workflow=workflow
        )
        
        # 运行转换
        print(f"\n[Step 3] 运行AIKG转换（这可能需要几分钟）")
        print("-" * 60)
        
        op_name_result, success, task_info = await task.run()
        
        print("-" * 60)
        
        # 检查结果
        if success:
            print(f"\n[SUCCESS] {op_name} 转换成功！")
            
            # 保存生成的代码
            output_file = project_root / "output" / f"{op_name}_triton_ascend.py"
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(task_info.get('coder_code', ''))
            print(f"[INFO] 代码已保存到: {output_file}")
            
            return op_name_result, success, task_info
        else:
            print(f"\n[ERROR] {op_name} 转换失败")
            error_log = task_info.get('verifier_error', 'Unknown error')
            print(f"错误信息: {error_log[:200]}...")  # 只打印前200字符
            return op_name_result, success, task_info
            
    except Exception as e:
        error_msg = f"转换过程发生异常: {str(e)}"
        print(f"\n[ERROR] {op_name}: {error_msg}")
        return op_name, False, {'verifier_error': error_msg}