import numpy as np


KERNEL='''
def swish_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const TILE_LENGTH: i32 = 128;
    const loop_count: i32 = (dim + TILE_LENGTH - 1) / TILE_LENGTH;
    const USED_CORES: i32 = batch_size;
    const blockIdx: i32 = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        const zero_vec = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const one_vec = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const neg_x_vec = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const exp_neg_x_vec = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const one_plus_exp_vec = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const sigmoid_vec = LocalTensor(VECCALC, f16, TILE_LENGTH);
        for i in 0..loop_count by 1 {
            const offset: i32 = batch_idx * dim + i * TILE_LENGTH;
            mut actual_tile_length: i32 = TILE_LENGTH;
            if i == loop_count - 1 {
                actual_tile_length = dim - i * TILE_LENGTH;
            }
            const x_local = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_local = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);
            Duplicate(zero_vec, 0.0, actual_tile_length);
            Sub(neg_x_vec, zero_vec, x_local, actual_tile_length);
            Exp(exp_neg_x_vec, neg_x_vec, actual_tile_length);
            Duplicate(one_vec, 1.0, actual_tile_length);
            Add(one_plus_exp_vec, one_vec, exp_neg_x_vec, actual_tile_length);
            Reciprocal(sigmoid_vec, one_plus_exp_vec, actual_tile_length);
            Mul(z_local, x_local, sigmoid_vec, actual_tile_length);
        }
    }
}
'''
