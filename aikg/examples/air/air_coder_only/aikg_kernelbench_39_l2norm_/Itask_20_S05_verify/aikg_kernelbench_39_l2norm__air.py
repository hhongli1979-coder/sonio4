import numpy as np


KERNEL='''
def l2_norm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const D: i32 = 16384;
    const TILE: i32 = 128;
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = B;
    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        mut sum_sq: f32 = 0.0;
        const work_tensor = LocalTensor(VECCALC, f32, 8);
        const sum_temp = LocalTensor(VECCALC, f32, 1);
        for start in 0..D by TILE {
            mut tile_len: i32 = TILE;
            if start + TILE > D {
                tile_len = D - start;
            }
            const offset_x: i32 = batch_idx * D + start;
            const x_tile = LocalTensor(VECIN, x, tile_len, offset_x, TILE, 1);
            const square_tile = LocalTensor(VECCALC, f32, TILE);
            Mul(square_tile, x_tile, x_tile, tile_len);
            ReduceSum(sum_temp, square_tile, work_tensor, tile_len);
            sum_sq = sum_sq + sum_temp[0];
        }
        const eps: f32 = 1e-12;
        const norm_val: f32 = sqrt(sum_sq + eps);
        for start in 0..D by TILE {
            mut tile_len: i32 = TILE;
            if start + TILE > D {
                tile_len = D - start;
            }
            const offset: i32 = batch_idx * D + start;
            const x_tile = LocalTensor(VECIN, x, tile_len, offset, TILE, 1);
            const z_tile = LocalTensor(VECOUT, z, tile_len, offset, TILE, 1);
            const norm_vec = LocalTensor(VECCALC, f32, TILE);
            Duplicate(norm_vec, norm_val, tile_len);
            Div(z_tile, x_tile, norm_vec, tile_len);
        }
    }
}
'''
