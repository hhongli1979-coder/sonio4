import numpy as np


KERNEL='''
def sigmoid_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = batch_size;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const neg_x_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const exp_neg_x = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const one_plus_exp = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const scalar_vec = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const loop_count: i32 = dim / TILE_LENGTH;
        for i in 0..loop_count by 1 {
            const offset: i32 = blockIdx * dim + i * TILE_LENGTH;
            const actual_tile_length: i32 = TILE_LENGTH;
            const x_local = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_local = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);
            Duplicate(scalar_vec, 0.0, actual_tile_length);
            Sub(neg_x_tile, scalar_vec, x_local, actual_tile_length);
            Exp(exp_neg_x, neg_x_tile, actual_tile_length);
            Duplicate(scalar_vec, 1.0, actual_tile_length);
            Add(one_plus_exp, scalar_vec, exp_neg_x, actual_tile_length);
            Reciprocal(z_local, one_plus_exp, actual_tile_length);
        }
    }
}
'''
