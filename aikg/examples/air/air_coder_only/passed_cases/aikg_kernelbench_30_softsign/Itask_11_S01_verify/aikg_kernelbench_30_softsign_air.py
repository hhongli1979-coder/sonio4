import numpy as np


KERNEL='''
def softsign_custom(x : GlobalTensor<f16>, z : GlobalTensor<f16>) {
    const batch_size : i32 = 16;
    const dim : i32 = 16384;
    const TILE_LENGTH : i32 = 128;
    const USED_CORES : i32 = batch_size;
    const blockIdx : i32 = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch_idx : i32 = blockIdx;
        const num_tiles : i32 = dim / TILE_LENGTH;
        for i in 0..num_tiles by 1 {
            const offset : i32 = batch_idx * dim + i * TILE_LENGTH;
            const x_tile = LocalTensor(VECIN, x, TILE_LENGTH, offset, TILE_LENGTH, 1);
            const z_tile = LocalTensor(VECOUT, z, TILE_LENGTH, offset, TILE_LENGTH, 1);
            const abs_x = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Abs(abs_x, x_tile, TILE_LENGTH);
            const ones = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Duplicate(ones, 1.0, TILE_LENGTH);
            const denominator = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Add(denominator, ones, abs_x, TILE_LENGTH);
            Div(z_tile, x_tile, denominator, TILE_LENGTH);
        }
    }
}
'''
