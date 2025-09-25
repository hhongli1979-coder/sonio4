import numpy as np


KERNEL='''
def selu_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const BLOCK_LENGTH: i32 = dim;
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = batch_size;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        const scalar_duplicate = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const exp_x = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const exp_minus_one = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const alpha_exp = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const selected = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const mask = LocalTensor(VECCALC, u8, TILE_LENGTH);
        const loop_count: i32 = (BLOCK_LENGTH + TILE_LENGTH - 1) / TILE_LENGTH;
        for i in loop_count {
            const offset: i32 = batch_idx * BLOCK_LENGTH + i * TILE_LENGTH;
            mut actual_tile_length: i32 = TILE_LENGTH;
            if i == loop_count - 1 {
                actual_tile_length = BLOCK_LENGTH - i * TILE_LENGTH;
            }
            const x_local = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_local = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);
            Duplicate(scalar_duplicate, 0.0, actual_tile_length);
            Compare(mask, x_local, scalar_duplicate, "Enum::GT", actual_tile_length);
            Exp(exp_x, x_local, actual_tile_length);
            Duplicate(scalar_duplicate, -1.0, actual_tile_length);
            Add(exp_minus_one, exp_x, scalar_duplicate, actual_tile_length);
            Duplicate(scalar_duplicate, 1.6732632423543772, actual_tile_length);
            Mul(alpha_exp, exp_minus_one, scalar_duplicate, actual_tile_length);
            Select(selected, mask, x_local, alpha_exp, "Enum::SEL_MODE_0", actual_tile_length);
            Duplicate(scalar_duplicate, 1.0507009873554805, actual_tile_length);
            Mul(z_local, selected, scalar_duplicate, actual_tile_length);
        }
    }
}
'''
