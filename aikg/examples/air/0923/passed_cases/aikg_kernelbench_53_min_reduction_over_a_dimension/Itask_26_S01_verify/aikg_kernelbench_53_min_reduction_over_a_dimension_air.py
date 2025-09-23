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
        
        z_tile = AllocTensor(z_queue)
        
        # Process first row (row=0)
        row0_offset: i32 = batch_offset + 0 * dim2
        row0_tile = load_input(x_queue, x, row0_offset, dim2, f32)
        DataCopy(z_tile, row0_tile, dim2)
        FreeTensor(x_queue, row0_tile)
        
        # Process remaining rows from row=1 to dim1-1
        num_remaining_rows: i32 = dim1 - 1
        for i in range(num_remaining_rows):
            row: i32 = i + 1
            row_offset: i32 = batch_offset + row * dim2
            row_tile = load_input(x_queue, x, row_offset, dim2, f32)
            Min(z_tile, z_tile, row_tile, dim2)
            FreeTensor(x_queue, row_tile)
        
        z_offset: i32 = block_idx * dim2
        store_output(z_queue, z, z_offset, z_tile, dim2, f32)

KERNEL = aikg_kernelbench_53_min_reduction_over_a_dimension_custom