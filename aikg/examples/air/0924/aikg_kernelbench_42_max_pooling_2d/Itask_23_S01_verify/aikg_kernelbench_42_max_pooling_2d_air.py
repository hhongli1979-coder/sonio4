import numpy as np

from pyair.api import *

kernel_size: i32 = 2
stride: i32 = 2
padding: i32 = 1
dilation: i32 = 3

@air_kernel
def aikg_kernelbench_42_max_pooling_2d_custom(
    x: GlobalTensor[f32],
    batch_size: i32,
    channels: i32,
    height: i32,
    width: i32,
    z: GlobalTensor[f32],
):
    block_idx = GetBlockIdx()
    num_cores: i32 = 16
    total_work: i32 = batch_size * channels
    work_per_core: i32 = (total_work + num_cores - 1) // num_cores
    start_work: i32 = block_idx * work_per_core
    end_work: i32 = start_work + work_per_core
    if end_work > total_work:
        end_work = total_work
    
    if block_idx < num_cores:
        pipe = Pipe()
        output_h: i32 = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        output_w: i32 = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        
        for work_index in range(start_work, end_work):
            b: i32 = work_index // channels
            c: i32 = work_index % channels
            for out_h in range(output_h):
                for out_w in range(output_w):
                    max_val: mut[f32] = -1e10
                    for kh in range(kernel_size):
                        for kw in range(kernel_size):
                            in_h: i32 = out_h * stride - padding + kh * dilation
                            in_w: i32 = out_w * stride - padding + kw * dilation
                            if in_h >= 0 and in_h < height and in_w >= 0 and in_w < width:
                                input_offset: i32 = b * channels * height * width + c * height * width + in_h * width + in_w
                                val: f32 = x[[input_offset]]
                                if val > max_val:
                                    max_val = val
                    output_offset: i32 = b * channels * output_h * output_w + c * output_h * output_w + out_h * output_w + out_w
                    z[[output_offset]] = max_val

KERNEL = aikg_kernelbench_42_max_pooling_2d_custom