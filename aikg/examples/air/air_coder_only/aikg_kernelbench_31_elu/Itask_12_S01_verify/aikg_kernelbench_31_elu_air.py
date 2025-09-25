import numpy as np


KERNEL='''
def elu_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const dim_size: i32 = 16384;
    const BLOCK_LENGTH: i32 = dim_size;
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = batch_size;

    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const mask = LocalTensor(VECCALC, u8, TILE_LENGTH);
        const exp_x = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const exp_minus_one = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const alpha_exp = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const scalar_vec = LocalTensor(VECCALC, f16, TILE_LENGTH);

        const alpha_val: f16 = (f16)(1.0);
        const minus_one_val: f16 = (f16)(-1.0);
        const zero_val: f16 = (f16)(0.0);

        const loop_count: i32 = (BLOCK_LENGTH + TILE_LENGTH - 1) / TILE_LENGTH;
        for i in loop_count {
            const offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH;
            mut actual_tile_length: i32 = TILE_LENGTH;
            if i == loop_count - 1 {
                actual_tile_length = BLOCK_LENGTH - i * TILE_LENGTH;
            }
            const x_local = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_local = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);

            Duplicate(scalar_vec, zero_val, actual_tile_length);
            Compare(mask, x_local, scalar_vec, "Enum::GE", actual_tile_length);

            Exp(exp_x, x_local, actual_tile_length);

            Duplicate(scalar_vec, minus_one_val, actual_tile_length);
            Add(exp_minus_one, exp_x, scalar_vec, actual_tile_length);

            Duplicate(scalar_vec, alpha_val, actual_tile_length);
            Mul(alpha_exp, exp_minus_one, scalar_vec, actual_tile_length);

            Select(z_local, mask, x_local, alpha_exp, "Enum::SEL_MODE_0", actual_tile_length);
        }
    }
}
'''
