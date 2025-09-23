import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_50_product_reduction_over_a_dimension_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = batch
    if block_idx < used_cores:
        pipe = Pipe()
        TILE_SIZE: i32 = 128
        num_tiles: i32 = (dim2 + TILE_SIZE - 1) // TILE_SIZE

        x_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        z_queue = Queue(VECOUT, f32, 1, TILE_SIZE)

        for tile_idx in range(num_tiles):
            offset_in_dim2: i32 = tile_idx * TILE_SIZE
            current_tile_size: i32 = TILE_SIZE
            if tile_idx == num_tiles - 1:
                current_tile_size = dim2 - offset_in_dim2

            z_tile = AllocTensor(z_queue)
            Duplicate(z_tile, 1.0, current_tile_size)

            for row in range(dim1):
                global_offset: i32 = block_idx * dim1 * dim2 + row * dim2 + offset_in_dim2
                x_tile = load_input(x_queue, x, global_offset, current_tile_size, f32)
                Mul(z_tile, z_tile, x_tile, current_tile_size)
                FreeTensor(x_queue, x_tile)

            z_offset: i32 = block_idx * dim2 + offset_in_dim2
            store_output(z_queue, z, z_offset, z_tile, current_tile_size, f32)

KERNEL = aikg_kernelbench_50_product_reduction_over_a_dimension_custom