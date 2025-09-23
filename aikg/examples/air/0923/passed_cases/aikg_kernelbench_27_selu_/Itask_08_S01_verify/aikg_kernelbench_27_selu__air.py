import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_27_selu_custom(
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
        scalar_duplicate_tbuf = TBuf(f16, TILE_LENGTH)
        exp_x_tbuf = TBuf(f16, TILE_LENGTH)
        exp_minus_one_tbuf = TBuf(f16, TILE_LENGTH)
        alpha_exp_tbuf = TBuf(f16, TILE_LENGTH)
        selected_tbuf = TBuf(f16, TILE_LENGTH)
        
        mask = Get(mask_tbuf)
        scalar_duplicate = Get(scalar_duplicate_tbuf)
        exp_x = Get(exp_x_tbuf)
        exp_minus_one = Get(exp_minus_one_tbuf)
        alpha_exp = Get(alpha_exp_tbuf)
        selected = Get(selected_tbuf)

        for i in range(BLOCK_LENGTH // TILE_LENGTH):
            offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH

            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)
            
            # Compute mask: x > 0
            Duplicate(scalar_duplicate, 0.0, TILE_LENGTH)
            Compare(mask, x_local, scalar_duplicate, "Enum::GT", TILE_LENGTH)
            
            # Compute exp(x)
            Exp(exp_x, x_local, TILE_LENGTH)
            
            # Compute exp(x) - 1
            Duplicate(scalar_duplicate, -1.0, TILE_LENGTH)
            Add(exp_minus_one, exp_x, scalar_duplicate, TILE_LENGTH)
            
            # Compute alpha * (exp(x) - 1)
            Duplicate(scalar_duplicate, 1.6732632423543772, TILE_LENGTH)  # alpha
            Mul(alpha_exp, exp_minus_one, scalar_duplicate, TILE_LENGTH)
            
            # Select based on mask
            Select(selected, mask, x_local, alpha_exp, "Enum::SEL_MODE_0", TILE_LENGTH)
            
            # Multiply by scale
            Duplicate(scalar_duplicate, 1.0507009873554805, TILE_LENGTH)  # scale
            Mul(z_alloc, selected, scalar_duplicate, TILE_LENGTH)
            
            FreeTensor(in_que, x_local)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)


KERNEL = aikg_kernelbench_27_selu_custom