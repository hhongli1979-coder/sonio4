import numpy as np

from pyair.api import *


@air_kernel
def swish_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    BLOCK_LENGTH: i32 = dim_size
    blockIdx = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        tmp1_tbuf = TBuf(f16, TILE_LENGTH)
        tmp2_tbuf = TBuf(f16, TILE_LENGTH)

        scalar_vec = Get(scalar_tbuf)
        tmp1 = Get(tmp1_tbuf)
        tmp2 = Get(tmp2_tbuf)

        num_tiles: i32 = BLOCK_LENGTH // TILE_LENGTH

        for i in range(num_tiles):
            offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH
            x_tile = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_tile = AllocTensor(out_que)

            Duplicate(scalar_vec, 0.0, TILE_LENGTH)
            Sub(tmp1, scalar_vec, x_tile, TILE_LENGTH)

            Exp(tmp2, tmp1, TILE_LENGTH)

            Duplicate(scalar_vec, 1.0, TILE_LENGTH)
            Add(tmp1, scalar_vec, tmp2, TILE_LENGTH)

            Reciprocal(tmp2, tmp1, TILE_LENGTH)

            Mul(z_tile, x_tile, tmp2, TILE_LENGTH)

            FreeTensor(in_que, x_tile)
            store_output(out_que, z, offset, z_tile, TILE_LENGTH, f16)


KERNEL = swish_custom