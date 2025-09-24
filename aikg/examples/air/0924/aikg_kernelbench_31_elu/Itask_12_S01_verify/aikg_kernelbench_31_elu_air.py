import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_31_elu_custom(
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
        mask_tbuf = TBuf(u8, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        exp_x_tbuf = TBuf(f16, TILE_LENGTH)
        exp_minus_one_tbuf = TBuf(f16, TILE_LENGTH)
        
        mask = Get(mask_tbuf)
        scalar_dup = Get(scalar_tbuf)
        exp_x = Get(exp_x_tbuf)
        exp_minus_one = Get(exp_minus_one_tbuf)

        for i in range(BLOCK_LENGTH // TILE_LENGTH):
            offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH

            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)

            # Create mask for x >= 0
            Duplicate(scalar_dup, 0.0, TILE_LENGTH)
            Compare(mask, x_local, scalar_dup, "Enum::GE", TILE_LENGTH)

            # Compute exp(x)
            Exp(exp_x, x_local, TILE_LENGTH)

            # Compute exp(x) - 1.0
            Duplicate(scalar_dup, 1.0, TILE_LENGTH)
            Sub(exp_minus_one, exp_x, scalar_dup, TILE_LENGTH)

            # Select output: x if mask true, else exp(x)-1 (alpha=1.0)
            Select(z_alloc, mask, x_local, exp_minus_one, "Enum::SEL_MODE_0", TILE_LENGTH)

            FreeTensor(in_que, x_local)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)


KERNEL = aikg_kernelbench_31_elu_custom