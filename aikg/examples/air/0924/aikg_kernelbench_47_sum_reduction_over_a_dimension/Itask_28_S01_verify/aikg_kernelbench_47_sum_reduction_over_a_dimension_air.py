import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_47_sum_reduction_over_a_dimension_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = batch
    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, 128)
        z_queue = Queue(VECOUT, f32, 1, 128)
        
        acc_tbuf = TBuf(f32, 128)
        acc_vec = Get(acc_tbuf)
        
        batch_offset: i32 = block_idx * dim1 * dim2
        z_batch_offset: i32 = block_idx * dim2
        num_blocks: i32 = dim2 // 128
        
        for block_idx2 in range(num_blocks):
            col_offset: i32 = block_idx2 * 128
            Duplicate(acc_vec, 0.0, 128)
            
            for row in range(dim1):
                offset: i32 = batch_offset + row * dim2 + col_offset
                x_tile = load_input(x_queue, x, offset, 128, f32)
                Add(acc_vec, acc_vec, x_tile, 128)
                FreeTensor(x_queue, x_tile)
            
            z_offset: i32 = z_batch_offset + col_offset
            z_tile = AllocTensor(z_queue)
            DataCopy(z_tile, acc_vec, 128)
            store_output(z_queue, z, z_offset, z_tile, 128, f32)


KERNEL = aikg_kernelbench_47_sum_reduction_over_a_dimension_custom