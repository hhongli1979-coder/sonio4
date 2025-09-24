import numpy as np

from pyair.api import *

@air_kernel
def product_reduction_over_a_dimension_custom(x: GlobalTensor[f32], batch_size: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = batch_size
    if block_idx < used_cores:
        pipe = Pipe()
        TILE: i32 = 128  # Tile size

        # Create Queues
        x_queue = Queue(VECIN, f32, 1, TILE)
        z_queue = Queue(VECOUT, f32, 1, TILE)

        # Temporary buffer for accumulating product
        product_tbuf = TBuf(f32, TILE)
        product_vec = Get(product_tbuf)

        batch_offset: i32 = block_idx * dim1 * dim2

        # Loop over blocks of dim2
        for col_start in range(0, dim2, TILE):
            tile_size: i32 = min(TILE, dim2 - col_start)

            # Initialize product to 1.0
            Duplicate(product_vec, 1.0, tile_size)

            # Loop over dim1 rows
            for row in range(dim1):
                offset: i32 = batch_offset + row * dim2 + col_start
                x_tile = load_input(x_queue, x, offset, tile_size, f32)
                Mul(product_vec, product_vec, x_tile, tile_size)
                FreeTensor(x_queue, x_tile)

            # Store result
            z_offset: i32 = block_idx * dim2 + col_start
            z_tile = AllocTensor(z_queue)
            DataCopy(z_tile, product_vec, tile_size)
            store_output(z_queue, z, z_offset, z_tile, tile_size, f32)

KERNEL = product_reduction_over_a_dimension_custom