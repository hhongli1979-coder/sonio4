import numpy as np


KERNEL='''
def layernorm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const F: i32 = 4;
    const D1: i32 = 8;
    const D2: i32 = 64;
    const ELEMENTS_PER_SAMPLE: i32 = F * D1 * D2;
    const TILE_LENGTH: i32 = 128;
    const NUM_TILES_PER_SAMPLE: i32 = ELEMENTS_PER_SAMPLE / TILE_LENGTH;
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = B;
    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        mut sum_total: f32 = 0.0;
        for tile_idx in 0..NUM_TILES_PER_SAMPLE by 1 {
            const offset: i32 = batch_idx * ELEMENTS_PER_SAMPLE + tile_idx * TILE_LENGTH;
            const x_tile = LocalTensor(VECIN, x, TILE_LENGTH, offset, TILE_LENGTH, 1);
            const workspace = LocalTensor(VECCALC, f32, 8);
            const sum_vec = LocalTensor(VECCALC, f32, 8);
            ReduceSum(sum_vec, x_tile, workspace, TILE_LENGTH);
            const block_sum: f32 = sum_vec[0];
            sum_total = sum_total + block_sum;
        }
        const mean_val: f32 = sum_total / (f32)(ELEMENTS_PER_SAMPLE);
        mut var_sum_total: f32 = 0.0;
        for tile_idx in 0..NUM_TILES_PER_SAMPLE by 1 {
            const offset: i32 = batch_idx * ELEMENTS_PER_SAMPLE + tile_idx * TILE_LENGTH;
            const x_tile = LocalTensor(VECIN, x, TILE_LENGTH, offset, TILE_LENGTH, 1);
            const diff_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
            const square_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
            const mean_vec = LocalTensor(VECCALC, f32, TILE_LENGTH);
            Duplicate(mean_vec, mean_val, TILE_LENGTH);
            Sub(diff_tile, x_tile, mean_vec, TILE_LENGTH);
            Mul(square_tile, diff_tile, diff_tile, TILE_LENGTH);
            const workspace_var = LocalTensor(VECCALC, f32, 8);
            const var_sum_vec = LocalTensor(VECCALC, f32, 8);
            ReduceSum(var_sum_vec, square_tile, workspace_var, TILE_LENGTH);
            const block_var_sum: f32 = var_sum_vec[0];
            var_sum_total = var_sum_total + block_var_sum;
        }
        const variance_val: f32 = var_sum_total / (f32)(ELEMENTS_PER_SAMPLE);
        const std_val: f32 = sqrt(variance_val + 1e-05);
        for tile_idx in 0..NUM_TILES_PER_SAMPLE by 1 {
            const offset: i32 = batch_idx * ELEMENTS_PER_SAMPLE + tile_idx * TILE_LENGTH;
            const x_tile = LocalTensor(VECIN, x, TILE_LENGTH, offset, TILE_LENGTH, 1);
            const z_tile = LocalTensor(VECOUT, z, TILE_LENGTH, offset, TILE_LENGTH, 1);
            const diff_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
            const mean_vec = LocalTensor(VECCALC, f32, TILE_LENGTH);
            const std_vec = LocalTensor(VECCALC, f32, TILE_LENGTH);
            Duplicate(mean_vec, mean_val, TILE_LENGTH);
            Sub(diff_tile, x_tile, mean_vec, TILE_LENGTH);
            Duplicate(std_vec, std_val, TILE_LENGTH);
            Div(z_tile, diff_tile, std_vec, TILE_LENGTH);
        }
    }
}
'''
