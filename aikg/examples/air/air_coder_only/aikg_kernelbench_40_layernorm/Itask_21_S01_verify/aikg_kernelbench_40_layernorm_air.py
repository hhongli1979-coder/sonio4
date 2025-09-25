import numpy as np


KERNEL='''
def layernorm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const features: i32 = 4;
    const dim1: i32 = 8;
    const dim2: i32 = 64;
    const elements_per_sample: i32 = features * dim1 * dim2; // 2048
    const eps: f32 = 1e-05;
    const TILE_LEN: i32 = 128;
    const num_tiles_per_sample: i32 = elements_per_sample / TILE_LEN; // 16

    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = batch_size;

    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        const base_offset: i32 = batch_idx * elements_per_sample;

        // 定义局部张量
        const x_tile = LocalTensor(VECCALC, f32, TILE_LEN);
        const mean_vec = LocalTensor(VECCALC, f32, TILE_LEN);
        const diff = LocalTensor(VECCALC, f32, TILE_LEN);
        const square = LocalTensor(VECCALC, f32, TILE_LEN);
        const workspace = LocalTensor(VECCALC, f32, 8);
        const block_sum_vec = LocalTensor(VECCALC, f32, 1);

        // 计算均值
        mut total_sum: f32 = 0.0;
        for tile_idx in 0..num_tiles_per_sample by 1 {
            const offset: i32 = base_offset + tile_idx * TILE_LEN;
            const x_in = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
            ReduceSum(block_sum_vec, x_in, workspace, TILE_LEN);
            const block_sum: f32 = block_sum_vec[0];
            total_sum = total_sum + block_sum;
        }
        const mean_val: f32 = total_sum / (f32)(elements_per_sample);

        // 计算方差
        mut total_var_sum: f32 = 0.0;
        for tile_idx in 0..num_tiles_per_sample by 1 {
            const offset: i32 = base_offset + tile_idx * TILE_LEN;
            const x_in = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
            Duplicate(mean_vec, mean_val, TILE_LEN);
            Sub(diff, x_in, mean_vec, TILE_LEN);
            Mul(square, diff, diff, TILE_LEN);
            ReduceSum(block_var_sum_vec, square, workspace, TILE_LEN);
            const block_var_sum: f32 = block_var_sum_vec[0];
            total_var_sum = total_var_sum + block_var_sum;
        }
        const variance_val: f32 = total_var_sum / (f32)(elements_per_sample);
        const std_val: f32 = sqrt(variance_val + eps);

        // 归一化
        for tile_idx in 0..num_tiles_per_sample by 1 {
            const offset: i32 = base_offset + tile_idx * TILE_LEN;
            const x_in = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
            const z_out = LocalTensor(VECOUT, z, TILE_LEN, offset, TILE_LEN, 1);
            Duplicate(mean_vec, mean_val, TILE_LEN);
            Sub(diff, x_in, mean_vec, TILE_LEN);
            Duplicate(mean_vec, std_val, TILE_LEN); // 重用 mean_vec 作为 std 向量
            Div(z_out, diff, mean_vec, TILE_LEN);
        }
    }
}
'''
