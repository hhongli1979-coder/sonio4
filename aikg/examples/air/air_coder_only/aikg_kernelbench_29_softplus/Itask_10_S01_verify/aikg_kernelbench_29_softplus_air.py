import numpy as np


KERNEL='''
def softplus_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = batch_size;
    const block_idx = GetBlockIdx();
    if block_idx < USED_CORES {
        const exp_x = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const one_vec = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const one_plus_exp = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const loop_count: i32 = (dim + TILE_LENGTH - 1) / TILE_LENGTH;
        for i in 0..loop_count by 1 {
            const offset: i32 = block_idx * dim + i * TILE_LENGTH;
            mut actual_tile_length: i32 = TILE_LENGTH;
            if i == loop_count - 1 {
                actual_tile_length = dim - i * TILE_LENGTH;
            }
            const x_local = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_local = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);
            Exp(exp_x, x_local, actual_tile_length);
            Duplicate(one_vec, 1.0, actual_tile_length);
            Add(one_plus_exp, one_vec, exp_x, actual_tile_length);
            Ln(z_local, one_plus_exp, actual_tile_length);
        }
    }
}
'''
