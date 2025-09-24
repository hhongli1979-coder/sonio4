import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_30_softsign_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    BLOCK_LENGTH: i32 = dim_size
    USED_CORES: i32 = batch_size
    blockIdx = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        abs_tbuf = TBuf(f16, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        denom_tbuf = TBuf(f16, TILE_LENGTH)
        
        abs_tensor = Get(abs_tbuf)
        scalar_tensor = Get(scalar_tbuf)
        denom_tensor = Get(denom_tbuf)

        for i in range(BLOCK_LENGTH // TILE_LENGTH):
            offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH
            
            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)
            
            Abs(abs_tensor, x_local, TILE_LENGTH)
            Duplicate(scalar_tensor, 1.0, TILE_LENGTH)
            Add(denom_tensor, scalar_tensor, abs_tensor, TILE_LENGTH)
            Div(z_alloc, x_local, denom_tensor, TILE_LENGTH)
            
            FreeTensor(in_que, x_local)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)


KERNEL = aikg_kernelbench_30_softsign_custom