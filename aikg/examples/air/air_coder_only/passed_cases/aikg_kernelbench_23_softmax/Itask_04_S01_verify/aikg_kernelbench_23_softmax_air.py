import numpy as np


KERNEL='''
def softmax_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const TILE_SIZE: i32 = 128;
    const num_tiles: i32 = dim / TILE_SIZE;
    const block_idx = GetBlockIdx();
    const used_cores: i32 = batch_size;
    if block_idx < used_cores {
        const batch_start: i32 = block_idx * dim;
        const acc = LocalTensor(VECCALC, f32, TILE_SIZE);
        const tmp = LocalTensor(VECCALC, f32, TILE_SIZE);
        const sum_acc = LocalTensor(VECCALC, f32, TILE_SIZE);
        const max_val_vec = LocalTensor(VECCALC, f32, 8);
        const sum_val_vec = LocalTensor(VECCALC, f32, 8);
        const workspace = LocalTensor(VECCALC, f32, 8);
        Duplicate(acc, -3.4e+38, TILE_SIZE);
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = batch_start + tile_idx * TILE_SIZE;
            const x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1);
            Max(acc, acc, x_tile, TILE_SIZE);
        }
        ReduceMax(max_val_vec, acc, workspace, TILE_SIZE);
        const max_val: f32 = max_val_vec[0];
        Duplicate(sum_acc, 0.0, TILE_SIZE);
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = batch_start + tile_idx * TILE_SIZE;
            const x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1);
            Duplicate(tmp, max_val, TILE_SIZE);
            Sub(tmp, x_tile, tmp, TILE_SIZE);
            Exp(tmp, tmp, TILE_SIZE);
            Add(sum_acc, sum_acc, tmp, TILE_SIZE);
        }
        ReduceSum(sum_val_vec, sum_acc, workspace, TILE_SIZE);
        const sum_exp: f32 = sum_val_vec[0];
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = batch_start + tile_idx * TILE_SIZE;
            const x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1);
            const z_tile = LocalTensor(VECOUT, z, TILE_SIZE, offset, TILE_SIZE, 1);
            Duplicate(tmp, max_val, TILE_SIZE);
            Sub(tmp, x_tile, tmp, TILE_SIZE);
            Exp(tmp, tmp, TILE_SIZE);
            Duplicate(acc, sum_exp, TILE_SIZE);
            Div(z_tile, tmp, acc, TILE_SIZE);
        }
    }
}
'''
