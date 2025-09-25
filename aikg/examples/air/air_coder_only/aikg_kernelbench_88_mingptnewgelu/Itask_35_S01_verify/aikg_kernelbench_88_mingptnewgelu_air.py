import numpy as np


KERNEL='''
def aikg_kernelbench_88_mingptnewgelu_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const dim: i32 = 2048;
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = batch_size;
    const blockIdx: i32 = GetBlockIdx();
    if blockIdx < USED_CORES {
        const pi: f32 = 3.141592653589793;
        const two_over_pi: f32 = 2.0 / pi;
        const factor: f32 = sqrt(two_over_pi);
        const cubic_factor: f32 = 0.044715;
        const half: f32 = 0.5;
        const temp1 = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const temp2 = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const temp3 = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const temp4 = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const temp5 = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const temp6 = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const scalar_cubic_factor_vec = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const scalar_factor_vec = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const scalar_half_vec = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const scalar_one_vec = LocalTensor(VECCALC, f32, TILE_LENGTH);
        const loop_count: i32 = (dim + TILE_LENGTH - 1) / TILE_LENGTH;
        for i in 0..loop_count by 1 {
            mut actual_tile_length: i32 = TILE_LENGTH;
            if i == loop_count - 1 {
                actual_tile_length = dim - i * TILE_LENGTH;
            }
            const offset: i32 = blockIdx * dim + i * TILE_LENGTH;
            const x_tile = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_tile = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);
            Duplicate(scalar_cubic_factor_vec, cubic_factor, actual_tile_length);
            Duplicate(scalar_factor_vec, factor, actual_tile_length);
            Duplicate(scalar_half_vec, half, actual_tile_length);
            Duplicate(scalar_one_vec, 1.0, actual_tile_length);
            Mul(temp1, x_tile, x_tile, actual_tile_length);
            Mul(temp1, temp1, x_tile, actual_tile_length);
            Mul(temp2, temp1, scalar_cubic_factor_vec, actual_tile_length);
            Add(temp3, x_tile, temp2, actual_tile_length);
            Mul(temp4, temp3, scalar_factor_vec, actual_tile_length);
            Tanh(temp5, temp4, actual_tile_length);
            Add(temp6, scalar_one_vec, temp5, actual_tile_length);
            Mul(z_tile, x_tile, temp6, actual_tile_length);
            Mul(z_tile, z_tile, scalar_half_vec, actual_tile_length);
        }
    }
}
'''
