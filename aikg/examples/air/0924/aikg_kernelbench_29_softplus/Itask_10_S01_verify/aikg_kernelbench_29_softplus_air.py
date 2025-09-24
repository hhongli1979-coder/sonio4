import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_29_softplus_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = batch_size

    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f16, 1, TILE_LENGTH)
        z_queue = Queue(VECOUT, f16, 1, TILE_LENGTH)
        num_tiles: i32 = dim_size // TILE_LENGTH

        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        exp_tbuf = TBuf(f16, TILE_LENGTH)
        add_tbuf = TBuf(f16, TILE_LENGTH)

        scalar_vec: LocalTensor[f16] = Get(scalar_tbuf)
        exp_vec: LocalTensor[f16] = Get(exp_tbuf)
        add_vec: LocalTensor[f16] = Get(add_tbuf)

        batch_offset: i32 = block_idx * dim_size

        Duplicate(scalar_vec, 1.0, TILE_LENGTH)

        for tile_idx in range(num_tiles):
            offset: i32 = batch_offset + tile_idx * TILE_LENGTH
            x_tile: LocalTensor[f16] = load_input(x_queue, x, offset, TILE_LENGTH, f16)
            z_tile: LocalTensor[f16] = AllocTensor(z_queue)

            Exp(exp_vec, x_tile, TILE_LENGTH)
            Add(add_vec, scalar_vec, exp_vec, TILE_LENGTH)
            Ln(z_tile, add_vec, TILE_LENGTH)

            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, TILE_LENGTH, f16)

KERNEL = aikg_kernelbench_29_softplus_custom