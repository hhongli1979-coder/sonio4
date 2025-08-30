import numpy as np


air_code='''
def aikg_kernelbench_40_layernorm(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const BATCH_SIZE: i32 = 16;
    const FEATURES: i32 = 4;
    const DIM1: i32 = 8;
    const DIM2: i32 = 64;
    const ELEMENTS_PER_BATCH: i32 = FEATURES * DIM1 * DIM2; // 2048
    const TILE_SIZE: i32 = 128;
    const NUM_TILES: i32 = ELEMENTS_PER_BATCH / TILE_SIZE; // 16
    const USED_CORES: i32 = 1;
    const EPS: f32 = 1e-05;
    
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        for b in BATCH_SIZE {
            // Compute mean for batch b
            const acc_sum = LocalTensor(VECCALC, f32, TILE_SIZE);
            Duplicate(acc_sum, 0.0, TILE_SIZE);
            
            for i in NUM_TILES {
                const offset = b * ELEMENTS_PER_BATCH + i * TILE_SIZE;
                const data_tile = LocalTensor(VECIN, x, TILE_SIZE, offset);
                Add(acc_sum, acc_sum, data_tile, TILE_SIZE);
            }
            
            const sum_scalar = LocalTensor(VECCALC, f32, 1);
            const work_buf_mean = LocalTensor(VECCALC, f32, 8);
            ReduceSum(sum_scalar, acc_sum, work_buf_mean, TILE_SIZE);
            const mean_val: f32 = sum_scalar[0] / (ELEMENTS_PER_BATCH as f32);
            
            // Compute variance for batch b
            mut sum_sq_val: f32 = 0.0;
            for i in NUM_TILES {
                const offset = b * ELEMENTS_PER_BATCH + i * TILE_SIZE;
                const data_tile = LocalTensor(VECIN, x, TILE_SIZE, offset);
                const diff_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                const mean_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                Duplicate(mean_tile, mean_val, TILE_SIZE);
                Sub(diff_tile, data_tile, mean_tile, TILE_SIZE);
                
                const sq_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                Mul(sq_tile, diff_tile, diff_tile, TILE_SIZE);
                
                const sq_sum_tile = LocalTensor(VECCALC, f32, 1);
                const work_buf_var = LocalTensor(VECCALC, f32, 8);
                ReduceSum(sq_sum_tile, sq_tile, work_buf_var, TILE_SIZE);
                sum_sq_val = sum_sq_val + sq_sum_tile[0];
            }
            const variance_val: f32 = sum_sq_val / (ELEMENTS_PER_BATCH as f32);
            const std_val: f32 = sqrt(variance_val + EPS);
            
            // Normalization for batch b
            for i in NUM_TILES {
                const offset = b * ELEMENTS_PER_BATCH + i * TILE_SIZE;
                const data_tile = LocalTensor(VECIN, x, TILE_SIZE, offset);
                const diff_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                const mean_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                Duplicate(mean_tile, mean_val, TILE_SIZE);
                Sub(diff_tile, data_tile, mean_tile, TILE_SIZE);
                
                const std_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                Duplicate(std_tile, std_val, TILE_SIZE);
                
                const output_tile = LocalTensor(VECOUT, z, TILE_SIZE, offset);
                Div(output_tile, diff_tile, std_tile, TILE_SIZE);
            }
        }
    }
}
'''
