import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_53_min_reduction_over_a_dimension_custom(
    x: GlobalTensor[f32],
    batch: i32,
    dim1: i32,
    dim2: i32,
    z: GlobalTensor[f32],
):
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = batch
    if block_idx < used_cores:
        pipe = Pipe()
        batch_offset: i32 = block_idx * dim1 * dim2
        x_queue = Queue(VECIN, f32, 1, dim2)
        z_queue = Queue(VECOUT, f32, 1, dim2)
        
        min_tbuf = TBuf(f32, dim2)
        min_values = Get(min_tbuf)
        
        first_row_offset: i32 = batch_offset + 0 * dim2
        first_row = load_input(x_queue, x, first_row_offset, dim2, f32)
        DataCopy(min_values, first_row, dim2)
        FreeTensor(x_queue, first_row)
        
        for row in range(dim1):
            if row > 0:
                row_offset: i32 = batch_offset + row * dim2
                current_row = load_input(x_queue, x, row_offset, dim2, f32)
                Min(min_values, min_values, current_row, dim2)
                FreeTensor(x_queue, current_row)
        
        z_tile = AllocTensor(z_queue)
        DataCopy(z_tile, min_values, dim2)
        store_output(z_queue, z, block_idx * dim2, z_tile, dim2, f32)

KERNEL = aikg_kernelbench_53_min_reduction_over_a_dimension_custom