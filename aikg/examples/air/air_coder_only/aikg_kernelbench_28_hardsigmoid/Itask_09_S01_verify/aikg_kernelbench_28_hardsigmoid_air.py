import numpy as np


KERNEL='''
def hardsigmoid_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = batch_size;
    const BLOCK_LENGTH: i32 = dim;
    const blockIdx: i32 = GetBlockIdx();
    if blockIdx < USED_CORES {
        const const_three: LocalTensor<f16> = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const const_six: LocalTensor<f16> = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const const_one: LocalTensor<f16> = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const const_zero: LocalTensor<f16> = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const temp1: LocalTensor<f16> = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const temp2: LocalTensor<f16> = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const loop_count: i32 = (BLOCK_LENGTH + TILE_LENGTH - 1) / TILE_LENGTH;
        for i in 0..loop_count {
            const offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH;
            mut actual_tile_length: i32 = TILE_LENGTH;
            if i == loop_count - 1 {
                actual_tile_length = BLOCK_LENGTH - i * TILE_LENGTH;
            }
            const x_local: LocalTensor<f16> = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_local: LocalTensor<f16> = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);
            const three_val: f16 = (f16)3.0;
            Duplicate(const_three, three_val, actual_tile_length);
            Add(temp1, x_local, const_three, actual_tile_length);
            const six_val: f16 = (f16)6.0;
            Duplicate(const_six, six_val, actual_tile_length);
            Div(temp2, temp1, const_six, actual_tile_length);
            const one_val: f16 = (f16)1.0;
            Duplicate(const_one, one_val, actual_tile_length);
            Min(temp1, temp2, const_one, actual_tile_length);
            const zero_val: f16 = (f16)0.0;
            Duplicate(const_zero, zero_val, actual_tile_length);
            Max(z_local, temp1, const_zero, actual_tile_length);
        }
    }
}
'''
