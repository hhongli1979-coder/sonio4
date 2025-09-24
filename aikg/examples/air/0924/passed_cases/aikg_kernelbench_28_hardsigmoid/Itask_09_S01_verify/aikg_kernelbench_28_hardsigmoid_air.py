import numpy as np

from pyair.api import *

@air_kernel
def hardsigmoid_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    blockIdx = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        temp_buf1_tbuf = TBuf(f16, TILE_LENGTH)
        temp_buf2_tbuf = TBuf(f16, TILE_LENGTH)

        scalar = Get(scalar_tbuf)
        temp_buf1 = Get(temp_buf1_tbuf)
        temp_buf2 = Get(temp_buf2_tbuf)

        num_tiles: i32 = dim // TILE_LENGTH
        for i in range(num_tiles):
            offset: i32 = blockIdx * dim + i * TILE_LENGTH
            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)

            Duplicate(scalar, 3.0, TILE_LENGTH)
            Add(temp_buf1, x_local, scalar, TILE_LENGTH)

            Duplicate(scalar, 6.0, TILE_LENGTH)
            Div(temp_buf2, temp_buf1, scalar, TILE_LENGTH)

            Duplicate(scalar, 0.0, TILE_LENGTH)
            Max(temp_buf1, temp_buf2, scalar, TILE_LENGTH)

            Duplicate(scalar, 1.0, TILE_LENGTH)
            Min(z_alloc, temp_buf1, scalar, TILE_LENGTH)

            FreeTensor(in_que, x_local)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)

KERNEL = hardsigmoid_custom