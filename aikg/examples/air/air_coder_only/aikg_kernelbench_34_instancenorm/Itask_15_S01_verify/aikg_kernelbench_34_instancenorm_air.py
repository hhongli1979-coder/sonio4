import numpy as np


KERNEL='''
def instancenorm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const features: i32 = 4;
    const dim1: i32 = 8;
    const dim2: i32 = 256;
    const hw_size: i32 = dim1 * dim2;
    const eps: f32 = 1e-05;
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = 16;
    const total_pairs: i32 = batch_size * features;
    const pairs_per_block: i32 = total_pairs / USED_CORES;
    
    if blockIdx < USED_CORES {
        const work_tensor = LocalTensor(VECCALC, f32, 8);
        const sum_tile = LocalTensor(VECCALC, f32, 1);
        const means = LocalTensor(VECCALC, f32, pairs_per_block);
        const stds = LocalTensor(VECCALC, f32, pairs_per_block);
        const mean_vec = LocalTensor(VECCALC, f32, 128);
        const diff_tile = LocalTensor(VECCALC, f32, 128);
        const square_diff_tile = LocalTensor(VECCALC, f32, 128);
        const std_vec = LocalTensor(VECCALC, f32, 128);
        
        const start_pair: i32 = blockIdx * pairs_per_block;
        const end_pair: i32 = start_pair + pairs_per_block;
        const num_tiles: i32 = hw_size / 128;
        
        for pair_idx in start_pair..end_pair by 1 {
            const batch_idx: i32 = pair_idx / features;
            const feature_idx: i32 = pair_idx % features;
            const base_offset: i32 = batch_idx * (features * hw_size) + feature_idx * hw_size;
            const local_pair_idx: i32 = pair_idx - start_pair;
            
            mut total_sum: f32 = 0.0;
            for tile_idx in 0..num_tiles by 1 {
                const tile_offset: i32 = base_offset + tile_idx * 128;
                const x_tile = LocalTensor(VECIN, x, 128, tile_offset, 128, 1);
                ReduceSum(sum_tile, x_tile, work_tensor, 128);
                total_sum = total_sum + sum_tile[0];
            }
            const mean_val: f32 = total_sum / (f32)(hw_size);
            means[local_pair_idx] = mean_val;
            
            mut total_var_sum: f32 = 0.0;
            for tile_idx in 0..num_tiles by 1 {
                const tile_offset: i32 = base_offset + tile_idx * 128;
                const x_tile = LocalTensor(VECIN, x, 128, tile_offset, 128, 1);
                Duplicate(mean_vec, mean_val, 128);
                Sub(diff_tile, x_tile, mean_vec, 128);
                Mul(square_diff_tile, diff_tile, diff_tile, 128);
                ReduceSum(sum_tile, square_diff_tile, work_tensor, 128);
                total_var_sum = total_var_sum + sum_tile[0];
            }
            const var_val: f32 = total_var_sum / (f32)(hw_size);
            const std_val: f32 = sqrt(var_val + eps);
            stds[local_pair_idx] = std_val;
        }
        
        for pair_idx in start_pair..end_pair by 1 {
            const batch_idx: i32 = pair_idx / features;
            const feature_idx: i32 = pair_idx % features;
            const base_offset: i32 = batch_idx * (features * hw_size) + feature_idx * hw_size;
            const local_pair_idx: i32 = pair_idx - start_pair;
            const mean_val: f32 = means[local_pair_idx];
            const std_val: f32 = stds[local_pair_idx];
            
            for tile_idx in 0..num_tiles by 1 {
                const tile_offset: i32 = base_offset + tile_idx * 128;
                const x_tile = LocalTensor(VECIN, x, 128, tile_offset, 128, 1);
                const z_tile = LocalTensor(VECOUT, z, 128, tile_offset, 128, 1);
                Duplicate(mean_vec, mean_val, 128);
                Sub(diff_tile, x_tile, mean_vec, 128);
                Duplicate(std_vec, std_val, 128);
                Div(z_tile, diff_tile, std_vec, 128);
            }
        }
    }
}
'''
