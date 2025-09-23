import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_28_hardsigmoid_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    BLOCK_LENGTH: i32 = dim_size
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    blockIdx = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        add_tbuf = TBuf(f16, TILE_LENGTH)
        div_tbuf = TBuf(f16, TILE_LENGTH)
        min_tbuf = TBuf(f16, TILE_LENGTH)
        
        scalar = Get(scalar_tbuf)
        add_result = Get(add_tbuf)
        div_result = Get(div_tbuf)
        min_result = Get(min_tbuf)

        for i in range(BLOCK_LENGTH // TILE_LENGTH):
            offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH

            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)

            # Compute (x + 3) / 6
            Duplicate(scalar, 3.0, TILE_LENGTH)
            Add(add_result, x_local, scalar, TILE_LENGTH)
            FreeTensor(in_que, x_local)  # Release input early

            Duplicate(scalar, 6.0, TILE_LENGTH)
            Div(div_result, add_result, scalar, TILE_LENGTH)

            # Clip to [0, 1]: min(max(div_result, 0), 1)
            Duplicate(scalar, 1.0, TILE_LENGTH)
            Min(min_result, div_result, scalar, TILE_LENGTH)

            Duplicate(scalar, 0.0, TILE_LENGTH)
            Max(z_alloc, min_result, scalar, TILE_LENGTH)

            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)


KERNEL = aikg_kernelbench_28_hardsigmoid_custom