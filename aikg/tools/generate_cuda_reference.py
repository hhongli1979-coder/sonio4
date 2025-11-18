#!/usr/bin/env python3
"""
GPU侧：生成Triton-CUDA参考数据
输入：triton算子+torch module (类似19_ReLU.py)
输出：~/triton_cuda_output/op_name/op_name.pt
"""

import sys
import torch
import argparse
from pathlib import Path


def generate_reference(module_file: str, op_name: str, output_dir: str = "~/triton_cuda_output"):
    """
    生成CUDA参考数据
    
    Args:
        module_file: 算子模块文件路径 (包含Model类和get_inputs函数)
        op_name: 算子名称
        output_dir: 输出目录
    """
    # 检查CUDA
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
    
    # 固定随机种子为0（与kernel_verify_template保持一致）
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
    
    # 保存（只保存输出，输入在CPU上固定种子生成，不同平台一致）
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


def main():
    parser = argparse.ArgumentParser(description="生成Triton-CUDA参考数据")
    parser.add_argument('module_file', help='算子模块文件 (如 19_ReLU.py)')
    parser.add_argument('--op-name', help='算子名称 (默认为 aikg_文件名)')
    parser.add_argument('--output-dir', default='~/triton_cuda_output', help='输出目录')
    
    args = parser.parse_args()
    
    # 确定算子名称
    if args.op_name:
        op_name = args.op_name
    else:
        # 默认使用 aikg_ + 文件名（不含扩展名）
        filename = Path(args.module_file).stem
        op_name = f"aikg_{filename}"
    
    generate_reference(args.module_file, op_name, args.output_dir)


if __name__ == "__main__":
    main()

