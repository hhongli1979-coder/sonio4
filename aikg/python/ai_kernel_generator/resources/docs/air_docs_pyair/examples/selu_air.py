from pyair.api import *
from pyair.impl.vector_impl import LocalTensor


@air_kernel
def selu_custom(
    x: GlobalTensor[f16],
    z: GlobalTensor[f16],
):
    batch_size: i32 = 1
    dim_size: i32 = 128
    BLOCK_LENGTH: i32 = dim_size
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    blockIdx = GetBlockIdx()

    if blockIdx < USED_CORES:
        scalar_duplicate = LocalTensor(VECCALC, f16, TILE_LENGTH)
        exp_x = LocalTensor(VECCALC, f16, TILE_LENGTH)
        exp_minus_one = LocalTensor(VECCALC, f16, TILE_LENGTH)
        alpha_exp = LocalTensor(VECCALC, f16, TILE_LENGTH)
        selected = LocalTensor(VECCALC, f16, TILE_LENGTH)

        for i in range(BLOCK_LENGTH // TILE_LENGTH):
            offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH
            x_local = LocalTensor(VECIN, x, TILE_LENGTH, offset, TILE_LENGTH, 1)
            z_local = LocalTensor(VECOUT, z, TILE_LENGTH, offset, TILE_LENGTH, 1)

            Duplicate(scalar_duplicate, 0.0, TILE_LENGTH)
            mask = LocalTensor(VECCALC, u8, TILE_LENGTH)
            Compare(mask, x_local, scalar_duplicate, "Enum::GT", TILE_LENGTH)
            Exp(exp_x, x_local, TILE_LENGTH)
            Duplicate(scalar_duplicate, -1.0, TILE_LENGTH)
            Add(exp_minus_one, exp_x, scalar_duplicate, TILE_LENGTH)
            Duplicate(scalar_duplicate,1.67326, TILE_LENGTH)
            Mul(alpha_exp, exp_minus_one, scalar_duplicate, TILE_LENGTH)
            Select(selected, mask, x_local, alpha_exp, "Enum::SEL_MODE_0", TILE_LENGTH)
            Duplicate(scalar_duplicate,1.0507, TILE_LENGTH)
            Mul(z_local, selected, scalar_duplicate, TILE_LENGTH)



KERNEL = selu_custom
