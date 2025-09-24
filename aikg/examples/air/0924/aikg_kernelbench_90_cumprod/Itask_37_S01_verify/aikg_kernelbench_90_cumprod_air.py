import numpy as np

from pyair.api import *

@air_kernel
def cumprod_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, z: GlobalTensor[f32]):
    tile_len: i32 = 128
    num_tiles: i32 = dim1 // tile_len
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 16
    rows_per_core: i32 = batch // used_cores

    if block_idx < used_cores:
        pipe = Pipe()
        start_row: i32 = block_idx * rows_per_core
        x_queue = Queue(VECIN, f32, 1, tile_len)
        z_queue = Queue(VECOUT, f32, 1, tile_len)

        cumprod_local_tbuf = TBuf(f32, tile_len)
        running_prod_vec_tbuf = TBuf(f32, tile_len)

        cumprod_local = Get(cumprod_local_tbuf)
        running_prod_vec = Get(running_prod_vec_tbuf)

        for local_row in range(rows_per_core):
            row_idx: i32 = start_row + local_row
            running_prod: mut[f32] = 1.0

            for j in range(num_tiles):
                offset: i32 = row_idx * dim1 + j * tile_len

                x_tile = load_input(x_queue, x, offset, tile_len, f32)

                for i in range(tile_len):
                    if i == 0:
                        cumprod_local[[0]] = x_tile[[0]]
                    else:
                        cumprod_local[[i]] = cumprod_local[[i-1]] * x_tile[[i]]

                Duplicate(running_prod_vec, running_prod, tile_len)

                z_alloc = AllocTensor(z_queue)
                Mul(z_alloc, running_prod_vec, cumprod_local, tile_len)
                store_output(z_queue, z, offset, z_alloc, tile_len, f32)

                last_val: f32 = cumprod_local[[tile_len - 1]]
                running_prod = running_prod * last_val

                FreeTensor(x_queue, x_tile)

KERNEL = cumprod_custom