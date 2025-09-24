import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_51_argmax_over_a_dimension_custom(
    x: GlobalTensor[f32],
    batch: i32,
    dim1: i32,
    dim2: i32,
    z: GlobalTensor[u32],
):
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = batch
    if block_idx < used_cores:
        pipe = Pipe()
        batch_offset: i32 = block_idx * dim1 * dim2
        x_queue = Queue(VECIN, f32, 1, dim2)
        z_queue = Queue(VECOUT, u32, 1, dim2)
        
        max_values_tbuf = TBuf(f32, dim2)
        max_indices_tbuf = TBuf(u32, dim2)
        mask_tbuf = TBuf(u8, dim2)
        row_index_tbuf = TBuf(u32, dim2)
        
        max_values_vec = Get(max_values_tbuf)
        max_indices_vec = Get(max_indices_tbuf)
        mask_vec = Get(mask_tbuf)
        row_index_vec = Get(row_index_tbuf)
        
        for row in range(dim1):
            offset: i32 = batch_offset + row * dim2
            current_row = load_input(x_queue, x, offset, dim2, f32)
            
            if row == 0:
                DataCopy(max_values_vec, current_row, dim2)
                Duplicate(max_indices_vec, 0, dim2)
            else:
                Duplicate(row_index_vec, row, dim2)
                Compare(mask_vec, current_row, max_values_vec, "Enum::GT", dim2)
                Select(max_values_vec, mask_vec, current_row, max_values_vec, "Enum::SEL_MODE_0", dim2)
                Select(max_indices_vec, mask_vec, row_index_vec, max_indices_vec, "Enum::SEL_MODE_0", dim2)
            
            FreeTensor(x_queue, current_row)
        
        z_tile = AllocTensor(z_queue)
        DataCopy(z_tile, max_indices_vec, dim2)
        store_output(z_queue, z, block_idx * dim2, z_tile, dim2, u32)

KERNEL = aikg_kernelbench_51_argmax_over_a_dimension_custom