import numpy as np


air_code='''
def aikg_kernelbench_24_logsoftmax(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 16;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const dim: i32 = 16384;
        const tile_size: i32 = 128;
        const num_tiles: i32 = dim / tile_size; // 128
        const row: i32 = blockIdx;
        
        // Step 1: Find max value per row
        const max_vec = LocalTensor(VECCALC, f32, tile_size);
        Duplicate(max_vec, -3.4e+38, tile_size);
        for tile_idx in num_tiles {
            const offset: i32 = row * dim + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            Max(max_vec, max_vec, x_tile, tile_size);
        }
        const final_max = LocalTensor(VECCALC, f32, 8);
        const workspace_max = LocalTensor(VECCALC, f32, 8);
        ReduceMax(final_max, max_vec, workspace_max, tile_size);
        const max_val: f32 = final_max[0];
        
        // Step 2: Compute sum(exp(x - max_val))
        const sum_acc = LocalTensor(VECCALC, f32, tile_size);
        Duplicate(sum_acc, 0.0, tile_size);
        for tile_idx in num_tiles {
            const offset: i32 = row * dim + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            const shifted_tile = LocalTensor(VECCALC, f32, tile_size);
            Sub(shifted_tile, x_tile, max_val, tile_size);
            const exp_tile = LocalTensor(VECCALC, f32, tile_size);
            Exp(exp_tile, shifted_tile, tile_size);
            Add(sum_acc, sum_acc, exp_tile, tile_size);
        }
        const sum_result = LocalTensor(VECCALC, f32, 8);
        const workspace_sum = LocalTensor(VECCALC, f32, 8);
        ReduceSum(sum_result, sum_acc, workspace_sum, tile_size);
        const sum_exp: f32 = sum_result[0];
        
        // Step 3: Compute log(sum_exp)
        const log_in = LocalTensor(VECCALC, f32, 1);
        SetValue(log_in, 0, sum_exp);
        const log_out = LocalTensor(VECCALC, f32, 1);
        Ln(log_out, log_in, 1);
        const log_sum_exp: f32 = log_out[0];
        
        // Step 4: Compute output: shifted - log_sum_exp
        for tile_idx in num_tiles {
            const offset: i32 = row * dim + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            const shifted_tile = LocalTensor(VECCALC, f32, tile_size);
            Sub(shifted_tile, x_tile, max_val, tile_size);
            const z_tile = LocalTensor(VECOUT, z, tile_size, offset);
            Sub(z_tile, shifted_tile, log_sum_exp, tile_size);
        }
    }
}
'''
