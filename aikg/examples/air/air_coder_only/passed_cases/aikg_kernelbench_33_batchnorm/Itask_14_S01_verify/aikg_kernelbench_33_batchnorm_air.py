import numpy as np


KERNEL='''
def aikg_kernelbench_33_batchnorm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 4;
    const features: i32 = 4;
    const dim1: i32 = 16;
    const dim2: i32 = 16;
    const hw_size: i32 = dim1 * dim2;  // 256
    const elements_per_channel: i32 = batch_size * hw_size;  // 1024
    const blocks_per_channel: i32 = 8;  // 1024 / 128 = 8
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = features;  // 4
    if blockIdx < USED_CORES {
        const channel_idx: i32 = blockIdx;
        // Define local tensors for computation
        const sum_acc: LocalTensor<f32> = LocalTensor(VECCALC, f32, 128);
        const sum_sq_acc: LocalTensor<f32> = LocalTensor(VECCALC, f32, 128);
        const diff_tile: LocalTensor<f32> = LocalTensor(VECCALC, f32, 128);
        const sq_tile: LocalTensor<f32> = LocalTensor(VECCALC, f32, 128);
        const mean_vec: LocalTensor<f32> = LocalTensor(VECCALC, f32, 128);
        const work_tensor: LocalTensor<f32> = LocalTensor(VECCALC, f32, 8);  // 32 bytes
        const sum_tensor: LocalTensor<f32> = LocalTensor(VECCALC, f32, 8);
        
        // Step 1: Compute mean for the channel
        Duplicate(sum_acc, 0.0, 128);
        for i in 0..blocks_per_channel by 1 {
            const b: i32 = i / 2;  // each batch has 2 spatial blocks
            const j: i32 = i % 2;  // spatial block index
            const offset: i32 = b * (features * hw_size) + channel_idx * hw_size + j * 128;
            const x_tile: LocalTensor<f32> = LocalTensor(VECIN, x, 128, offset, 128, 1);
            Add(sum_acc, sum_acc, x_tile, 128);
        }
        ReduceSum(sum_tensor, sum_acc, work_tensor, 128);
        const total_sum: f32 = sum_tensor[0];
        const mean_val: f32 = total_sum / 1024.0;
        
        // Step 2: Compute variance and std
        Duplicate(sum_sq_acc, 0.0, 128);
        for i in 0..blocks_per_channel by 1 {
            const b: i32 = i / 2;
            const j: i32 = i % 2;
            const offset: i32 = b * (features * hw_size) + channel_idx * hw_size + j * 128;
            const x_tile: LocalTensor<f32> = LocalTensor(VECIN, x, 128, offset, 128, 1);
            Duplicate(mean_vec, mean_val, 128);
            Sub(diff_tile, x_tile, mean_vec, 128);
            Mul(sq_tile, diff_tile, diff_tile, 128);
            Add(sum_sq_acc, sum_sq_acc, sq_tile, 128);
        }
        ReduceSum(sum_tensor, sum_sq_acc, work_tensor, 128);
        const total_sq_sum: f32 = sum_tensor[0];
        const variance_val: f32 = total_sq_sum / 1024.0;
        const std_val: f32 = sqrt(variance_val + 1e-05);
        
        // Step 3: Apply normalization
        for i in 0..blocks_per_channel by 1 {
            const b: i32 = i / 2;
            const j: i32 = i % 2;
            const offset: i32 = b * (features * hw_size) + channel_idx * hw_size + j * 128;
            const x_tile: LocalTensor<f32> = LocalTensor(VECIN, x, 128, offset, 128, 1);
            const z_tile: LocalTensor<f32> = LocalTensor(VECOUT, z, 128, offset, 128, 1);
            Duplicate(mean_vec, mean_val, 128);
            Sub(z_tile, x_tile, mean_vec, 128);
            Duplicate(mean_vec, std_val, 128);  // reuse for std_val
            Div(z_tile, z_tile, mean_vec, 128);
        }
    }
}
'''
