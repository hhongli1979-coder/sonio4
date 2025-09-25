import numpy as np


KERNEL='''
def l1_norm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const D: i32 = 16384;
    const TILE: i32 = 128;
    const num_tiles: i32 = D / TILE;
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = B;
    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        mut sum_abs: f32 = 0.0;
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = batch_idx * D + tile_idx * TILE;
            const x_tile = LocalTensor(VECIN, x, TILE, offset, TILE, 1);
            const abs_tile = LocalTensor(VECCALC, f32, TILE);
            Abs(abs_tile, x_tile, TILE);
            const work = LocalTensor(VECCALC, f32, 8);
            const sum_tile_val = LocalTensor(VECCALC, f32, 1);
            ReduceSum(sum_tile_val, abs_tile, work, TILE);
            sum_abs = sum_abs + sum_tile_val[0];
        }
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = batch_idx * D + tile_idx * TILE;
            const x_tile = LocalTensor(VECIN, x, TILE, offset, TILE, 1);
            const z_tile = LocalTensor(VECOUT, z, TILE, offset, TILE, 1);
            const sum_vec = LocalTensor(VECCALC, f32, TILE);
            Duplicate(sum_vec, sum_abs, TILE);
            Div(z_tile, x_tile, sum_vec, TILE);
        }
    }
}
'''
