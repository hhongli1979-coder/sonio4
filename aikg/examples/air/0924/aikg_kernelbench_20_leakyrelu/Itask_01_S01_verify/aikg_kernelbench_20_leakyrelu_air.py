import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_20_leakyrelu_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    # 定义常量
    negative_slope_val: f16 = f16(0.01)
    zero_val: f16 = f16(0.0)

    BLOCK_LENGTH: i32 = dim_size
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size

    blockIdx = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        mask_tbuf = TBuf(u8, TILE_LENGTH)
        slope_mul_tbuf = TBuf(f16, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)

        mask = Get(mask_tbuf)
        slope_mul = Get(slope_mul_tbuf)
        scalar_vec = Get(scalar_tbuf)

        num_tiles: i32 = BLOCK_LENGTH // TILE_LENGTH
        for i in range(num_tiles):
            offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH
            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)

            Duplicate(scalar_vec, zero_val, TILE_LENGTH)
            Compare(mask, x_local, scalar_vec, "Enum::GT", TILE_LENGTH)

            Duplicate(scalar_vec, negative_slope_val, TILE_LENGTH)
            Mul(slope_mul, x_local, scalar_vec, TILE_LENGTH)

            Select(z_alloc, mask, x_local, slope_mul, "Enum::SEL_MODE_0", TILE_LENGTH)

            FreeTensor(in_que, x_local)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)


KERNEL = aikg_kernelbench_20_leakyrelu_custom