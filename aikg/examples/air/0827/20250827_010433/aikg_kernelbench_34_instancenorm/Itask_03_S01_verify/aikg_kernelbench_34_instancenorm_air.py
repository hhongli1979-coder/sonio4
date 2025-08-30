import numpy as np


air_code='''
def instancenorm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const BATCH: i32 = 16;
    const FEATURES: i32 = 4;
    const DIM1: i32 = 8;
    const DIM2: i32 = 256;
    const SPATIAL_SIZE: i32 = DIM1 * DIM2; // 2048
    const USED_CORES: i32 = 16;
    const EPS: f32 = 1e-05;

    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const num_pairs_per_core: i32 = BATCH * FEATURES / USED_CORES; // 4
        const start_pair: i32 = blockIdx * num_pairs_per_core;
        const end_pair: i32 = start_pair + num_pairs_per_core;

        for pair_idx in start_pair..end_pair {
            const batch: i32 = pair_idx / FEATURES;
            const channel: i32 = pair_idx % FEATURES;
            const offset: i32 = batch * FEATURES * SPATIAL_SIZE + channel * SPATIAL_SIZE;

            // Load data from global to local memory
            const data_in = LocalTensor(VECIN, x, SPATIAL_SIZE, offset);
            const data_local = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
            Add(data_local, data_in, 0.0, SPATIAL_SIZE); // Copy data to local

            // Compute mean
            const work_sum = LocalTensor(VECCALC, f32, 8);
            const total_sum = LocalTensor(VECCALC, f32, 8);
            ReduceSum(total_sum, data_local, work_sum, SPATIAL_SIZE);
            const mean_val: f32 = total_sum[0] / (f32)SPATIAL_SIZE;

            // Compute variance
            const diff = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
            Sub(diff, data_local, mean_val, SPATIAL_SIZE); // diff = x - mean
            const square_diff = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
            Mul(square_diff, diff, diff, SPATIAL_SIZE); // square_diff = (x - mean)^2
            const work_var = LocalTensor(VECCALC, f32, 8);
            const sum_sq = LocalTensor(VECCALC, f32, 8);
            ReduceSum(sum_sq, square_diff, work_var, SPATIAL_SIZE);
            const var_val: f32 = sum_sq[0] / (f32)SPATIAL_SIZE;
            const std_val: f32 = sqrt(var_val + EPS);

            // Normalize and output
            const out = LocalTensor(VECOUT, z, SPATIAL_SIZE, offset);
            Sub(diff, data_local, mean_val, SPATIAL_SIZE); // Recompute diff for normalization
            Div(out, diff, std_val, SPATIAL_SIZE);
        }
    }
}
'''
