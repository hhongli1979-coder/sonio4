import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_52_argmin_over_a_dimension_custom(
    x: GlobalTensor[f32],
    batch_size: i32,
    dim1: i32,
    dim2: i32,
    z: GlobalTensor[u32],
):
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = batch_size
    if block_idx < used_cores:
        pipe = Pipe()
        TILE_LENGTH: i32 = 128
        num_blocks: i32 = (dim2 + TILE_LENGTH - 1) // TILE_LENGTH
        batch_offset: i32 = block_idx * dim1 * dim2
        x_queue = Queue(VECIN, f32, 1, TILE_LENGTH)
        z_queue = Queue(VECOUT, u32, 1, TILE_LENGTH)
        min_values_tbuf = TBuf(f32, TILE_LENGTH)
        min_indices_tbuf = TBuf(u32, TILE_LENGTH)
        min_values = Get(min_values_tbuf)
        min_indices = Get(min_indices_tbuf)
        
        for block_idx_col in range(num_blocks):
            col_start: i32 = block_idx_col * TILE_LENGTH
            tile_size: i32 = TILE_LENGTH
            if col_start + TILE_LENGTH > dim2:
                tile_size = dim2 - col_start
            
            for row in range(dim1):
                offset: i32 = batch_offset + row * dim2 + col_start
                x_tile = load_input(x_queue, x, offset, tile_size, f32)
                for col_index in range(tile_size):
                    value: f32 = x_tile[[col_index]]
                    if row == 0:
                        min_values[[col_index]] = value
                        min_indices[[col_index]] = u32(0)
                    else:
                        if value < min_values[[col_index]]:
                            min_values[[col_index]] = value
                            min_indices[[col_index]] = u32(row)
                FreeTensor(x_queue, x_tile)
            
            z_tile = AllocTensor(z_queue)
            DataCopy(z_tile, min_indices, tile_size)
            store_output(z_queue, z, block_idx * dim2 + col_start, z_tile, tile_size, u32)

KERNEL = aikg_kernelbench_52_argmin_over_a_dimension_custom