import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_41_max_pooling_1d_custom(
    x: GlobalTensor[f32],
    batch: i32,
    features: i32,
    seq_length: i32,
    z: GlobalTensor[f32],
):
    kernel_size: i32 = 4
    stride: i32 = 2
    padding: i32 = 2
    dilation: i32 = 3
    output_length: i32 = ((seq_length + 2 * padding - dilation * (kernel_size - 1) - 1) // stride) + 1
    
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 16
    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, seq_length)
        z_queue = Queue(VECOUT, f32, 1, 128)
        
        batch_idx: i32 = block_idx
        
        for f in range(features):
            offset_in: i32 = batch_idx * features * seq_length + f * seq_length
            x_tile: LocalTensor[f32] = load_input(x_queue, x, offset_in, seq_length, f32)
            
            z_tile: LocalTensor[f32] = AllocTensor(z_queue)
            
            for i in range(output_length):
                max_val: mut[f32] = 0.0 - 1e10
                for j in range(kernel_size):
                    pos: i32 = i * stride + j * dilation
                    val: f32
                    if pos >= padding and pos < padding + seq_length:
                        idx: i32 = pos - padding
                        val = x_tile[[idx]]
                    else:
                        val = 0.0 - 1e10
                    if val > max_val:
                        max_val = val
                z_tile[[i]] = max_val
            
            offset_out: i32 = batch_idx * features * output_length + f * output_length
            store_output(z_queue, z, offset_out, z_tile, output_length, f32)
            FreeTensor(x_queue, x_tile)

KERNEL = aikg_kernelbench_41_max_pooling_1d_custom