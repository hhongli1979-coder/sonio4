import os
import json
import numpy as np
from typing import Union, Literal, List, Tuple, Any
try:
    from ai_kernel_generator.utils.verify_debug import compare_with_debug, analyze_verification_failure, print_analysis_report
    DEBUG_AVAILABLE = True
except ImportError:
    DEBUG_AVAILABLE = False

from aikg_kernelbench_50_product_reduction_over_a_dimension_numpy import Model as FrameworkModel, get_inputs, get_init_inputs
TensorType = np.ndarray



from pyair import compile_air_and_run
from aikg_kernelbench_50_product_reduction_over_a_dimension_air import air_code



def save_tensor(tensor: TensorType, bin_path: str):
    """将numpy数组保存为二进制文件"""
    uint8_view = tensor.view(np.uint8)
    uint8_view.tofile(bin_path)

def load_tensor(bin_path: str, expect_tensor: TensorType) -> TensorType:
    """从二进制文件加载numpy数组"""
    uint8_array = np.fromfile(bin_path, dtype=np.uint8)
    arr = uint8_array.view(expect_tensor.dtype).reshape(expect_tensor.shape)
    return arr.astype(expect_tensor.dtype)


def gen_binary_data(inputs, outputs, data_dir):
    """生成二进制数据文件
    
    Args:
        inputs: 输入张量列表
        outputs: 输出张量列表或单个张量
        data_dir: 数据保存目录
    """
    os.makedirs(data_dir, exist_ok=True)
    
    # 创建输入输出目录
    input_dir = os.path.join(data_dir, "aikg_kernelbench_50_product_reduction_over_a_dimension", "input")
    output_dir = os.path.join(data_dir, "aikg_kernelbench_50_product_reduction_over_a_dimension", "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存输入数据
    for i, input_tensor in enumerate(inputs):
        if isinstance(input_tensor, TensorType):
            bin_path = os.path.join(input_dir, f"input{i}.bin")
            save_tensor(input_tensor, bin_path)
    
    # 处理输出数据
    if not isinstance(outputs, (list, tuple)):
        outputs = [outputs]  # 将单个张量转换为列表
    
    # 保存golden输出
    for i, output_tensor in enumerate(outputs):
        if isinstance(output_tensor, TensorType):
            golden_path = os.path.join(output_dir, f"output{i}_golden.bin")
            save_tensor(output_tensor, golden_path)

def load_binary_data(data_dir, reference_outputs):
    """加载二进制数据文件并转换为张量
    
    Args:
        data_dir: 数据目录
        reference_outputs: 参考输出张量列表或单个张量，用于确定数据类型和形状
    
    Returns:
        加载的张量列表
    """
    if not isinstance(reference_outputs, (list, tuple)):
        reference_outputs = [reference_outputs]
    
    output_dir = os.path.join(data_dir, "aikg_kernelbench_50_product_reduction_over_a_dimension", "output")
    loaded_outputs = []
    i = 0
    while True:
        output_path = os.path.join(output_dir, f"output{i}_actual.bin")
        if not os.path.exists(output_path):
            break
        if i >= len(reference_outputs):
            raise RuntimeError(f"输出文件数量({i+1})超过参考输出数量({len(reference_outputs)})")
        loaded_outputs.append(load_tensor(output_path, reference_outputs[i]))
        i += 1
    
    if not loaded_outputs:
        raise RuntimeError("未找到任何输出文件, 一般是因为输入数据类型和原任务的输入数据类型不匹配")
    
    return loaded_outputs


def get_limit(data_type):
    import numpy as np
    if data_type == np.float16:
        return 0.004
    elif data_type == np.int8:
        return 0.01
    else:
        return 0.004


def compare(framework_out_flatten, impl_out_flatten, limit, data_type):
    err_cnt = 0
    size = len(framework_out_flatten)
    abs_diff = np.abs(framework_out_flatten - impl_out_flatten)
    abs_ref = np.abs(framework_out_flatten)
    eps = 1e-8
    
    relative_error = np.where(abs_ref > eps, abs_diff / abs_ref, abs_diff)
    err_cnt = np.sum(relative_error > limit).astype(np.int32)
    limit_cnt = int(size * limit)
    if err_cnt > limit_cnt:
        error_msg = f"验证失败，输出不一致: err_cnt={err_cnt} / {limit_cnt}, dtype={data_type}, limit={limit}\n"
        error_msg += f"Framework output (first 10): {framework_out_flatten[:10]}\n"
        error_msg += f"Implementation output (first 10): {impl_out_flatten[:10]}"
        raise AssertionError(error_msg)

def verify_implementations():
    print('verify', __file__)
    """验证框架实现和具体实现的结果一致性"""
    # 获取运行模式
    backend = "cpu"  # 计算设备后端
    arch = "ascend910b4"  # 硬件架构
    dsl = "air"  # 实现方式
    
    
    # numpy 不需要设备设置
    

    # 获取初始化参数和输入数据
    init_params = get_init_inputs()
    framework_model = FrameworkModel(*init_params)
    
    
    inputs = get_inputs()
    
    
    # 运行框架实现
    framework_output = framework_model(*inputs)
    
    
    # 运行Triton实现
    impl_output = compile_air_and_run(air_code, framework_output.shape, framework_output.dtype, *inputs)
    

    if not isinstance(framework_output, (list, tuple)):
        framework_output = [framework_output]
    if not isinstance(impl_output, (list, tuple)):
        impl_output = [impl_output]
    
    for i, (fw_out, impl_out) in enumerate(zip(framework_output, impl_output)):
        data_type = framework_output[i].dtype
        limit = get_limit(data_type)
        
        framework_out_flatten = fw_out.flatten()
        impl_out_flatten = impl_out.flatten()
        

    if DEBUG_AVAILABLE and os.environ.get('AIKG_DEBUG_VERIFY', '0') == '1':
        compare_with_debug(framework_out_flatten, impl_out_flatten, limit, data_type, "aikg_kernelbench_50_product_reduction_over_a_dimension")
    else:
        compare(framework_out_flatten, impl_out_flatten, limit, data_type)
    
    # 构建验证成功信息
    import time
    import uuid
    
    # 生成唯一标识符，避免并发时的日志混乱
    verification_id = str(uuid.uuid4())[:8]
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    
    # 收集验证的基础信息
    verification_info = {
        "verification_id": verification_id,
        "timestamp": timestamp,
        "op_name": "aikg_kernelbench_50_product_reduction_over_a_dimension",
        "framework": "numpy",
        "backend": "cpu",
        "arch": "ascend910b4",
        "dsl": "air",
        "device_id": 0,
        "status": "成功"
    }
    
    # 收集输入输出信息
    output_shapes = [str(out.shape) if hasattr(out, 'shape') else str(type(out)) for out in framework_output]
    output_dtypes = [str(out.dtype) if hasattr(out, 'dtype') else str(type(out)) for out in framework_output]
    
    verification_info.update({
        "output_count": len(output_shapes),
        "output_shapes": output_shapes,
        "output_dtypes": output_dtypes
    })
    
    # 格式化输出，确保并发时不会混乱
    verification_log = f"""[{verification_id}] 验证结果: 成功
[{verification_id}] 算子: aikg_kernelbench_50_product_reduction_over_a_dimension | 框架: numpy | 后端: cpu | 架构: ascend910b4
[{verification_id}] DSL: air | 设备ID: 0 | 时间: {timestamp}
[{verification_id}] 输出数量: {len(output_shapes)} | 形状: {output_shapes} | 数据类型: {output_dtypes}
[{verification_id}] {'='*60}\n\n"""
    
    print(verification_log)


if __name__ == "__main__":
    verify_implementations()