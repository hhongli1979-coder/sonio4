import numpy as np


KERNEL='''
def kldivloss_custom(predictions: GlobalTensor<f32>, targets: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 8;
    const dim1: i32 = 4096;
    const TILE_SIZE: i32 = 128;
    const num_tiles: i32 = dim1 / TILE_SIZE;
    
    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = 1;
    
    if block_idx < used_cores {
        const log_p_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
        const log_t_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
        const diff_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
        const term_tile = LocalTensor(VECCALC, f32, TILE_SIZE);
        const sum_vec = LocalTensor(VECCALC, f32, 8);
        const workspace = LocalTensor(VECCALC, f32, 8);
        
        mut total_loss: f32 = 0.0;
        
        for batch_idx in 0..batch_size {
            mut sample_sum: f32 = 0.0;
            for tile_idx in 0..num_tiles {
                const offset: i32 = batch_idx * dim1 + tile_idx * TILE_SIZE;
                
                const predictions_tile = LocalTensor(VECIN, predictions, TILE_SIZE, offset, TILE_SIZE, 1);
                const targets_tile = LocalTensor(VECIN, targets, TILE_SIZE, offset, TILE_SIZE, 1);
                
                Ln(log_p_tile, predictions_tile, TILE_SIZE);
                Ln(log_t_tile, targets_tile, TILE_SIZE);
                Sub(diff_tile, log_t_tile, log_p_tile, TILE_SIZE);
                Mul(term_tile, targets_tile, diff_tile, TILE_SIZE);
                
                ReduceSum(sum_vec, term_tile, workspace, TILE_SIZE);
                const part_sum: f32 = sum_vec[0];
                sample_sum = sample_sum + part_sum;
            }
            total_loss = total_loss + sample_sum;
        }
        
        const avg_loss: f32 = total_loss / (f32)(batch_size);
        z[0] = avg_loss;
    }
}
'''
