import numpy as np

from pyair.api import *

kernel_size: i32 = 3
stride: i32 = 2
padding: i32 = 1
dilation: i32 = 3

@air_kernel
def aikg_kernelbench_43_Max_Pooling_3D_custom(
    x: GlobalTensor[f32],
    batch: i32,
    channels: i32,
    depth: i32,
    height: i32,
    width: i32,
    z: GlobalTensor[f32],
):
    block_idx = GetBlockIdx()
    used_cores: i32 = 16
    if block_idx < used_cores:
        pipe = Pipe()
        output_d: i32 = (depth + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        output_h: i32 = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        output_w: i32 = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        
        total_bc: i32 = batch * channels
        bc_per_core: i32 = total_bc // used_cores
        start_bc: i32 = block_idx * bc_per_core
        end_bc: i32 = start_bc + bc_per_core
        if block_idx == used_cores - 1:
            end_bc = total_bc
        
        for bc_idx in range(start_bc, end_bc):
            batch_idx: i32 = bc_idx // channels
            ch_idx: i32 = bc_idx % channels
            
            for out_d in range(output_d):
                for out_h in range(output_h):
                    for out_w in range(output_w):
                        max_val: mut[f32] = -1e10
                        for kd in range(kernel_size):
                            for kh in range(kernel_size):
                                for kw in range(kernel_size):
                                    padded_d_pos = out_d * stride + kd * dilation
                                    padded_h_pos = out_h * stride + kh * dilation
                                    padded_w_pos = out_w * stride + kw * dilation
                                    in_d = padded_d_pos - padding
                                    in_h = padded_h_pos - padding
                                    in_w = padded_w_pos - padding
                                    if in_d >= 0 and in_d < depth and in_h >= 0 and in_h < height and in_w >= 0 and in_w < width:
                                        input_offset = batch_idx * channels * depth * height * width + ch_idx * depth * height * width + in_d * height * width + in_h * width + in_w
                                        val: f32 = x[[input_offset]]
                                        print(val)
                                        if val > max_val:
                                            max_val = val
                        output_offset = batch_idx * channels * output_d * output_h * output_w + ch_idx * output_d * output_h * output_w + out_d * output_h * output_w + out_h * output_w + out_w
                        z[[output_offset]] = max_val

KERNEL = aikg_kernelbench_43_Max_Pooling_3D_custom
