import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_46_average_pooling_3d_custom(
    x: GlobalTensor[f16],
    n: i32,
    c: i32,
    d: i32,
    h: i32,
    w: i32,
    z: GlobalTensor[f16],
):
    block_idx = GetBlockIdx()
    # 计算使用的核心数，最多16个
    used_cores: i32 = 16
    if n * c < 16:
        used_cores = n * c
    else:
        used_cores = 16
    
    # 定义池化参数
    kernel_size: i32 = 3
    stride: i32 = 2
    padding: i32 = 1
    
    # 计算输出维度
    output_d: i32 = (d + 2 * padding - kernel_size) // stride + 1
    output_h: i32 = (h + 2 * padding - kernel_size) // stride + 1
    output_w: i32 = (w + 2 * padding - kernel_size) // stride + 1
    
    if block_idx < used_cores:
        pipe = Pipe()
        
        total_nc: i32 = n * c
        nc_per_core: i32 = (total_nc + used_cores - 1) // used_cores  # 向上取整
        start_nc: i32 = block_idx * nc_per_core
        end_nc: i32 = start_nc + nc_per_core
        if end_nc > total_nc:
            end_nc = total_nc
        
        num_nc_for_core: i32 = end_nc - start_nc
        for i in range(num_nc_for_core):
            nc_idx: i32 = start_nc + i
            n_idx: i32 = nc_idx // c
            c_idx: i32 = nc_idx % c
            
            for out_d in range(output_d):
                for out_h in range(output_h):
                    for out_w in range(output_w):
                        sum_val: f32 = 0.0
                        total_elements: i32 = kernel_size * kernel_size * kernel_size
                        
                        for kd in range(kernel_size):
                            for kh in range(kernel_size):
                                for kw in range(kernel_size):
                                    in_d: i32 = out_d * stride + kd - padding
                                    in_h: i32 = out_h * stride + kh - padding
                                    in_w: i32 = out_w * stride + kw - padding
                                    
                                    if in_d >= 0 and in_d < d and in_h >= 0 and in_h < h and in_w >= 0 and in_w < w:
                                        input_offset: i32 = n_idx * c * d * h * w + c_idx * d * h * w + in_d * h * w + in_h * w + in_w
                                        val: f16 = x[[input_offset]]
                                        sum_val = sum_val + f32(val)
                                    else:
                                        # 填充区域值为0
                                        sum_val = sum_val + 0.0
                        
                        avg_val: f16 = f16(sum_val / f32(total_elements))
                        output_offset: i32 = n_idx * c * output_d * output_h * output_w + c_idx * output_d * output_h * output_w + out_d * output_h * output_w + out_h * output_w + out_w
                        z[[output_offset]] = avg_val

KERNEL = aikg_kernelbench_46_average_pooling_3d_custom