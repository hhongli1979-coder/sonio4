#!/usr/bin/env python3
"""
统一的Triton-CUDA到Triton-Ascend转换脚本
自动检测环境（CUDA或Ascend），执行相应流程
"""

import sys
import asyncio
import subprocess
from pathlib import Path

# 导入项目已有的根目录函数（依赖env.sh设置的PYTHONPATH）
from ai_kernel_generator import get_project_root

# ==================== 配置区域 ====================

# SCP配置（用于从GPU机器传输数据到NPU机器）
USE_SCP = False  # 是否使用SCP自动传输
SCP_TARGET = "user@npu-server:~/triton_cuda_output"  # SCP目标地址
SCP_PASSWORD = None  # SSH密码（如果使用密钥认证则为None）

# 要转换的Triton-CUDA文件（绝对路径，必须配置）
# GPU侧：用于生成参考数据
# NPU侧：不使用此路径，而是从reference_dir读取
TRITON_CUDA_FILE = "/path/to/your/triton_cuda_file.py"  # 必须配置

# 算子名称（如果为None，则使用 aikg_文件名）
OP_NAME = None  # 例如: "my_relu"，None则为 "aikg_文件名"

# 参考数据目录
# GPU侧：输出目录
# NPU侧：读取目录（会扫描此目录下的所有算子文件夹）
REFERENCE_DIR = "~/triton_cuda_output"

# AIKG配置（默认值）
AIKG_CONFIG = "triton_ascend"
BACKEND = "ascend"
ARCH = "ascend910b4"
FRAMEWORK = "torch"
WORKFLOW = "default_workflow"

# ==================== 配置区域结束 ====================


def extract_op_name(file_path):
    """从文件路径提取算子名称：aikg_文件名"""
    filename = Path(file_path).stem
    return f"aikg_{filename}"


def check_cuda_available():
    """检查是否在CUDA环境"""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def check_npu_available():
    """检查是否在NPU环境"""
    try:
        result = subprocess.run(['npu-smi', 'info'], 
                              capture_output=True, 
                              timeout=5)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def run_cuda_pipeline(triton_cuda_file, op_name, output_dir):
    """运行CUDA侧流程：生成参考数据"""
    print("\n" + "="*60)
    print("CUDA环境检测成功 - 执行数据生成流程")
    print("="*60)
    
    # 使用绝对路径
    triton_file_path = Path(triton_cuda_file).expanduser().resolve()
    
    if not triton_file_path.exists():
        print(f"[ERROR] Triton-CUDA文件不存在: {triton_file_path}")
        print(f"[INFO] 请配置正确的绝对路径: TRITON_CUDA_FILE")
        return False
    
    # 生成参考数据
    print(f"\n[Step 1] 生成CUDA参考数据")
    print(f"  文件: {triton_file_path}")
    print(f"  算子: {op_name}")
    
    # 使用项目根目录函数（返回python/ai_kernel_generator目录）
    aikg_root = Path(get_project_root())
    project_root = aikg_root.parent.parent  # 向上两级到项目根目录
    cmd = [
        sys.executable,
        str(project_root / "tools" / "generate_cuda_reference.py"),
        str(triton_file_path),
        "--op-name", op_name,
        "--output-dir", output_dir
    ]
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("[ERROR] 参考数据生成失败")
        return False
    
    print("[SUCCESS] 参考数据生成完成")
    
    # SCP传输（独立模块，失败不阻塞）
    if USE_SCP:
        scp_transfer_data(output_dir, SCP_TARGET, SCP_PASSWORD)
    else:
        print(f"\n[INFO] 请手动传输数据到NPU机器:")
        ref_dir = Path(output_dir).expanduser()
        print(f"  scp -r {ref_dir} user@npu-machine:~/")
    
    return True


def scp_transfer_data(output_dir, target, password=None):
    """
    SCP传输数据（独立模块）
    失败时提示用户手动传输，但不阻塞流程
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
    except Exception:
        print("[WARN] 数据传输失败，请手动传输:")
        print(f"  scp -r {ref_dir} {target}")
        return False


async def run_npu_pipeline(op_name, reference_dir):
    """运行NPU侧流程：AIKG转换"""
    print("\n" + "="*60)
    print("NPU环境检测成功 - 执行AIKG转换流程")
    print("="*60)
    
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
    
    # 对每个算子运行转换
    all_success = True
    for current_op_name in op_names:
        print(f"\n{'='*60}")
        print(f"处理算子: {current_op_name}")
        print(f"{'='*60}")
        success = await run_single_op_conversion(current_op_name, reference_dir)
        if not success:
            all_success = False
    
    return all_success


async def run_single_op_conversion(op_name, reference_dir):
    """运行单个算子的转换"""
    # 使用项目根目录函数（返回python/ai_kernel_generator目录）
    aikg_root = Path(get_project_root())
    project_root = aikg_root.parent.parent  # 向上两级到项目根目录
    
    ref_dir = Path(reference_dir).expanduser()
    ref_file = ref_dir / op_name / f"{op_name}.pt"
    triton_cuda_saved = ref_dir / op_name / f"{op_name}_triton_cuda.py"
    
    from ai_kernel_generator.core.task import Task
    from ai_kernel_generator.config.config_validator import load_config
    from ai_kernel_generator.core.async_pool.device_pool import DevicePool
    
    # 加载配置
    print(f"\n[Step 1] 加载AIKG配置")
    config = load_config(AIKG_CONFIG, backend=BACKEND)
    
    # 启用参考数据模式
    config['use_reference_data'] = True
    config['reference_dir'] = str(ref_dir)
    
    print(f"  配置: {AIKG_CONFIG}")
    print(f"  参考数据目录: {reference_dir}")
    print(f"  参考数据文件: {ref_file}")
    print(f"  参考数据模式: 已启用")
    
    # 读取保存的Triton-CUDA代码作为任务描述
    if triton_cuda_saved.exists():
        with open(triton_cuda_saved, 'r', encoding='utf-8') as f:
            task_desc = f.read()
        print(f"  Triton-CUDA代码已加载")
    else:
        print(f"[ERROR] 未找到Triton-CUDA文件: {triton_cuda_saved}")
        return False
    
    # 创建任务
    print(f"\n[Step 2] 创建AIKG转换任务")
    print(f"  算子: {op_name}")
    print(f"  DSL: triton_ascend")
    print(f"  架构: {ARCH}")
    
    device_pool = DevicePool([0])
    
    task = Task(
        op_name=op_name,
        task_desc=task_desc,
        task_id=f"convert_{op_name}",
        dsl="triton_ascend",
        backend=BACKEND,
        arch=ARCH,
        framework=FRAMEWORK,
        config=config,
        device_pool=device_pool,
        workflow=WORKFLOW
    )
    
    # 运行转换
    print(f"\n[Step 3] 运行AIKG转换（这可能需要几分钟）")
    print("-" * 60)
    
    op_name_result, success, task_info = await task.run()
    
    print("-" * 60)
    
    # 检查结果
    if success:
        print(f"\n[SUCCESS] 转换成功！")
        print(f"\n生成的Triton-Ascend代码:")
        print("="*60)
        print(task_info.get('coder_code', ''))
        print("="*60)
        
        # 保存生成的代码
        output_file = project_root / "output" / f"{op_name}_triton_ascend.py"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            f.write(task_info.get('coder_code', ''))
        print(f"\n[INFO] 代码已保存到: {output_file}")
        
        return True
    else:
        print(f"\n[ERROR] 转换失败")
        error_log = task_info.get('verifier_error', 'Unknown error')
        print(f"\n错误信息:")
        print("="*60)
        print(error_log)
        print("="*60)
        return False


def main():
    """主函数"""
    print("\n" + "="*60)
    print("Triton-CUDA到Triton-Ascend自动转换工具")
    print("="*60)
    
    # 确定算子名称
    op_name = OP_NAME
    if not op_name:
        op_name = extract_op_name(TRITON_CUDA_FILE)
    
    print(f"\n配置信息:")
    print(f"  Triton-CUDA文件: {TRITON_CUDA_FILE}")
    print(f"  算子名称: {op_name if op_name else '(自动扫描所有)'}")
    print(f"  参考数据目录: {REFERENCE_DIR}")
    
    # 检测环境
    print(f"\n检测运行环境...")
    is_cuda = check_cuda_available()
    is_npu = check_npu_available()
    
    print(f"  CUDA可用: {is_cuda}")
    print(f"  NPU可用: {is_npu}")
    
    # 根据环境执行相应流程
    if is_cuda and not is_npu:
        # CUDA环境：生成参考数据
        if TRITON_CUDA_FILE == "/path/to/your/triton_cuda_file.py":
            print("\n[ERROR] 请配置 TRITON_CUDA_FILE 为实际的Triton-CUDA文件绝对路径")
            success = False
        else:
            success = run_cuda_pipeline(TRITON_CUDA_FILE, op_name, REFERENCE_DIR)
        
    elif is_npu and not is_cuda:
        # NPU环境：运行AIKG转换
        success = asyncio.run(run_npu_pipeline(op_name, REFERENCE_DIR))
        
    elif is_cuda and is_npu:
        print("\n[WARN] 同时检测到CUDA和NPU环境")
        print("[INFO] 默认执行CUDA流程（生成参考数据）")
        if TRITON_CUDA_FILE == "/path/to/your/triton_cuda_file.py":
            print("\n[ERROR] 请配置 TRITON_CUDA_FILE 为实际的Triton-CUDA文件绝对路径")
            success = False
        else:
            success = run_cuda_pipeline(TRITON_CUDA_FILE, op_name, REFERENCE_DIR)
        
    else:
        print("\n[ERROR] 未检测到CUDA或NPU环境")
        print("[INFO] 请确保在GPU或NPU机器上运行此脚本")
        success = False
    
    # 输出最终结果
    print("\n" + "="*60)
    if success:
        print("✅ 流程执行成功")
    else:
        print("❌ 流程执行失败")
    print("="*60 + "\n")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

