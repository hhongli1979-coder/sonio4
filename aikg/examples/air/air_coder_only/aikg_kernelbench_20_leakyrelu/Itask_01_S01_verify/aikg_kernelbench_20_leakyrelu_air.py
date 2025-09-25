import numpy as np


KERNEL='''
def aikg_kernelbench_20_leakyrelu_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const negative_slope: f16 = 0.01;
    const USED_CORES: i32 = batch_size;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const TILE_LENGTH: i32 = 128;
        const num_tiles: i32 = dim / TILE_LENGTH;
        const scalar_duplicate = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const mask = LocalTensor(VECCALC, u8, TILE_LENGTH);
        const scaled_x = LocalTensor(VECCALC, f16, TILE_LENGTH);
        for i in 0..num_tiles by 1 {
            const offset: i32 = blockIdx * dim + i * TILE_LENGTH;
            const actual_tile_length: i32 = TILE_LENGTH;
            const x_local = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_local = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);
            const zero_val: f16 = 0.0;
            Duplicate(scalar_duplicate, zero_val, actual_tile_length);
            Compare(mask, x_local, scalar_duplicate, "Enum::GT", actual_tile_length);
            Duplicate(scalar_duplicate, negative_slope, actual_tile_length);
            Mul(scaled_x, x_local, scalar_duplicate, actual_tile_length);
            Select(z_local, mask, x_local, scaled_x, "Enum::SEL_MODE_0", actual_tile_length);
        }
    }
}
'''
