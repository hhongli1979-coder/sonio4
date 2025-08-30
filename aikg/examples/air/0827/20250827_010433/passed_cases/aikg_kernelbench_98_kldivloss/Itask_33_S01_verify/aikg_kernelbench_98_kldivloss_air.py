import numpy as np


air_code='''
def aikg_kernelbench_98_kldivloss(predictions: GlobalTensor<f32>, targets: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 1;
    const BATCH_SIZE: i32 = 8;
    const DIM: i32 = 4096;
    const TILE_SIZE: i32 = 128;
    const NUM_TILES: i32 = 32; // DIM / TILE_SIZE
    const blockIdx = GetBlockIdx();
    
    if blockIdx < USED_CORES {
        mut total_sum: f32 = 0.0;
        
        for batch_idx in BATCH_SIZE {
            mut sample_sum: f32 = 0.0;
            
            for tile_idx in NUM_TILES {
                const offset: i32 = batch_idx * DIM + tile_idx * TILE_SIZE;
                
                // Load predictions tile and compute log
                const pred_vecin = LocalTensor(VECIN, predictions, TILE_SIZE, offset);
                const pred_calc = LocalTensor(VECCALC, f32, TILE_SIZE);
                Add(pred_calc, pred_vecin, 0.0, TILE_SIZE); // Copy to VECCALC
                const log_p_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                Ln(log_p_tile, pred_calc, TILE_SIZE); // log(predictions)
                
                // Load targets tile and compute log
                const target_vecin = LocalTensor(VECIN, targets, TILE_SIZE, offset);
                const target_calc = LocalTensor(VECCALC, f32, TILE_SIZE);
                Add(target_calc, target_vecin, 0.0, TILE_SIZE); // Copy to VECCALC
                const log_t_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                Ln(log_t_tile, target_calc, TILE_SIZE); // log(targets)
                
                // Compute diff = log(targets) - log(predictions)
                const diff_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                Sub(diff_tile, log_t_tile, log_p_tile, TILE_SIZE);
                
                // Compute term = targets * diff
                const term_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
                Mul(term_tile, target_calc, diff_tile, TILE_SIZE);
                
                // Reduce sum of term_tile
                const reduce_out = LocalTensor(VECCALC, f32, 8);
                const workspace = LocalTensor(VECCALC, f32, 8);
                ReduceSum(reduce_out, term_tile, workspace, TILE_SIZE);
                const tile_sum: f32 = reduce_out[0];
                sample_sum = sample_sum + tile_sum;
            }
            total_sum = total_sum + sample_sum;
        }
        
        const mean_loss: f32 = total_sum / 8.0; // Average over batch
        z[0] = mean_loss;
    }
}
'''
