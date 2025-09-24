import numpy as np

from pyair.api import *

@air_kernel
def gelu_custom(x: GlobalTensor[f16], batch_size: i32, dim_size: i32, z: GlobalTensor[f16]):
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    blockIdx: i32 = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        x_sq_tbuf = TBuf(f16, TILE_LENGTH)
        x_cube_tbuf = TBuf(f16, TILE_LENGTH)
        inner_tbuf = TBuf(f16, TILE_LENGTH)
        tanh_term_tbuf = TBuf(f16, TILE_LENGTH)

        scalar = Get(scalar_tbuf)
        x_sq = Get(x_sq_tbuf)
        x_cube = Get(x_cube_tbuf)
        inner = Get(inner_tbuf)
        tanh_term = Get(tanh_term_tbuf)

        for i in range(dim_size // TILE_LENGTH):
            offset: i32 = blockIdx * dim_size + i * TILE_LENGTH

            x_tile = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_tile = AllocTensor(out_que)

            Mul(x_sq, x_tile, x_tile, TILE_LENGTH)
            Mul(x_cube, x_sq, x_tile, TILE_LENGTH)

            Duplicate(scalar, f16(0.044715), TILE_LENGTH)
            Mul(x_sq, x_cube, scalar, TILE_LENGTH)

            Add(inner, x_tile, x_sq, TILE_LENGTH)

            Duplicate(scalar, f16(0.7978845608), TILE_LENGTH)
            Mul(x_cube, inner, scalar, TILE_LENGTH)

            Tanh(tanh_term, x_cube, TILE_LENGTH)

            Duplicate(scalar, f16(1.0), TILE_LENGTH)
            Add(inner, scalar, tanh_term, TILE_LENGTH)

            Mul(z_tile, x_tile, inner, TILE_LENGTH)

            Duplicate(scalar, f16(0.5), TILE_LENGTH)
            Mul(z_tile, z_tile, scalar, TILE_LENGTH)

            FreeTensor(in_que, x_tile)
            store_output(out_que, z, offset, z_tile, TILE_LENGTH, f16)

KERNEL = gelu_custom