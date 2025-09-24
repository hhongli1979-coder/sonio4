import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_44_average_pooling_1d_custom(
    x: GlobalTensor[f16],
    batch: i32,
    channels: i32,
    input_len: i32,
    z: GlobalTensor[f16],
):
    block_idx = GetBlockIdx()
    used_cores: i32 = 16
    if block_idx < used_cores:
        pipe = Pipe()
        padding: i32 = 1
        kernel_size: i32 = 4
        stride: i32 = 2
        output_len: i32 = (input_len + 2 * padding - kernel_size) // stride + 1
        
        total_batch_channels: i32 = batch * channels
        batch_channels_per_core: i32 = total_batch_channels // used_cores
        start_index: i32 = block_idx * batch_channels_per_core
        end_index: i32 = start_index + batch_channels_per_core
        if block_idx == used_cores - 1:
            end_index = total_batch_channels
        
        x_queue = Queue(VECIN, f16, 1, input_len)
        z_queue = Queue(VECOUT, f16, 1, output_len)
        
        for idx in range(start_index, end_index):
            b: i32 = idx // channels
            c: i32 = idx % channels
            
            offset_input: i32 = b * channels * input_len + c * input_len
            x_tile = load_input(x_queue, x, offset_input, input_len, f16)
            
            z_tile = AllocTensor(z_queue)
            
            for l in range(output_len):
                sum_val: f16 = 0.0
                for k in range(kernel_size):
                    pos: i32 = l * stride + k
                    idx_raw: i32 = pos - padding
                    if idx_raw >= 0 and idx_raw < input_len:
                        val: f16 = x_tile[[idx_raw]]
                        sum_val = sum_val + val
                avg_val: f16 = sum_val / f16(kernel_size)
                z_tile[[l]] = avg_val
            
            offset_output: i32 = b * channels * output_len + c * output_len
            store_output(z_queue, z, offset_output, z_tile, output_len, f16)
            
            FreeTensor(x_queue, x_tile)

KERNEL = aikg_kernelbench_44_average_pooling_1d_custom
