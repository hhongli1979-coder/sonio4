import numpy as np


KERNEL='''
def aikg_kernelbench_37_frobeniusnorm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const F: i32 = 64;
    const D1: i32 = 16;
    const D2: i32 = 16;
    const FD1D2: i32 = F * D1 * D2;
    const TILE_LENGTH: i32 = 128;
    const num_tiles: i32 = (FD1D2 + TILE_LENGTH - 1) / TILE_LENGTH;
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = B;
    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        const base_offset: i32 = batch_idx * FD1D2;
        mut sum_sq: f32 = 0.0;
        for tile_idx in 0..num_tiles {
            mut actual_len: i32 = TILE_LENGTH;
            if tile_idx == num_tiles - 1 {
                actual_len = FD1D2 - tile_idx * TILE_LENGTH;
            }
            const offset: i32 = base_offset + tile_idx * TILE_LENGTH;
            const x_tile = LocalTensor(VECIN, x, actual_len, offset, TILE_LENGTH, 1);
            const sq_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
            Mul(sq_tile, x_tile, x_tile, actual_len);
            const work_tensor = LocalTensor(VECCALC, f32, 8);
            const tile_sum = LocalTensor(VECCALC, f32, 1);
            ReduceSum(tile_sum, sq_tile, work_tensor, actual_len);
            sum_sq = sum_sq + tile_sum[0];
        }
        const norm: f32 = sqrt(sum_sq);
        for tile_idx in 0..num_tiles {
            mut actual_len: i32 = TILE_LENGTH;
            if tile_idx == num_tiles - 1 {
                actual_len = FD1D2 - tile_idx * TILE_LENGTH;
            }
            const offset: i32 = base_offset + tile_idx * TILE_LENGTH;
            const x_tile = LocalTensor(VECIN, x, actual_len, offset, TILE_LENGTH, 1);
            const z_tile = LocalTensor(VECOUT, z, actual_len, offset, TILE_LENGTH, 1);
            const norm_vec = LocalTensor(VECCALC, f32, TILE_LENGTH);
            Duplicate(norm_vec, norm, actual_len);
            Div(z_tile, x_tile, norm_vec, actual_len);
        }
    }
}
'''
