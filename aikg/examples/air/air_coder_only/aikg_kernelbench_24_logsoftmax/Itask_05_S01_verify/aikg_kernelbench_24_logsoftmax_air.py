import numpy as np


KERNEL='''
def aikg_kernelbench_24_logsoftmax_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const TILE_SIZE: i32 = 128;
    const num_tiles: i32 = dim / TILE_SIZE;
    const block_idx = GetBlockIdx();
    const used_cores: i32 = 16;
    if block_idx < used_cores {
        const batch_idx: i32 = block_idx;
        const acc = LocalTensor(VECCALC, f32, TILE_SIZE);
        const tmp = LocalTensor(VECCALC, f32, TILE_SIZE);
        const sum_acc = LocalTensor(VECCALC, f32, TILE_SIZE);
        const max_val_vec = LocalTensor(VECCALC, f32, 8);
        const workspace = LocalTensor(VECCALC, f32, 8);
        const sum_val_vec = LocalTensor(VECCALC, f32, 8);
        const exp_sum_vec = LocalTensor(VECCALC, f32, 1);
        const log_sum_vec = LocalTensor(VECCALC, f32, 1);
        const scalar_vec = LocalTensor(VECCALC, f32, TILE_SIZE);
        const row_offset: i32 = batch_idx * dim;
        Duplicate(acc, -3.4e+38, TILE_SIZE);
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = row_offset + tile_idx * TILE_SIZE;
            const x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1);
            Max(acc, acc, x_tile, TILE_SIZE);
        }
        ReduceMax(max_val_vec, acc, workspace, TILE_SIZE);
        const max_val: f32 = max_val_vec[0];
        Duplicate(sum_acc, 0.0, TILE_SIZE);
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = row_offset + tile_idx * TILE_SIZE;
            const x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1);
            Duplicate(scalar_vec, max_val, TILE_SIZE);
            Sub(tmp, x_tile, scalar_vec, TILE_SIZE);
            Exp(tmp, tmp, TILE_SIZE);
            Add(sum_acc, sum_acc, tmp, TILE_SIZE);
        }
        ReduceSum(sum_val_vec, sum_acc, workspace, TILE_SIZE);
        const exp_sum: f32 = sum_val_vec[0];
        exp_sum_vec[0] = exp_sum;
        Ln(log_sum_vec, exp_sum_vec, 1);
        const log_sum: f32 = log_sum_vec[0];
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = row_offset + tile_idx * TILE_SIZE;
            const x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1);
            Duplicate(scalar_vec, max_val, TILE_SIZE);
            Sub(tmp, x_tile, scalar_vec, TILE_SIZE);
            const z_tile = LocalTensor(VECOUT, z, TILE_SIZE, offset, TILE_SIZE, 1);
            Duplicate(scalar_vec, log_sum, TILE_SIZE);
            Sub(z_tile, tmp, scalar_vec, TILE_SIZE);
        }
    }
}
'''
