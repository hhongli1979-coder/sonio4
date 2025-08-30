import numpy as np


air_code='''
def aikg_kernelbench_97_cosinesimilarityloss(predictions: GlobalTensor<f32>, targets: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const TILE_LENGTH: i32 = 128;
        const REP: i32 = 32;  // 4096 / 128
        mut dot_sum: f32 = 0.0;
        mut norm_p_sq_sum: f32 = 0.0;
        mut norm_t_sq_sum: f32 = 0.0;
        
        for i in REP {
            const offset = i * TILE_LENGTH;
            const pred_tile = LocalTensor(VECIN, predictions, TILE_LENGTH, offset);
            const target_tile = LocalTensor(VECIN, targets, TILE_LENGTH, offset);
            
            // Compute dot product part
            const prod_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
            Mul(prod_tile, pred_tile, target_tile, TILE_LENGTH);
            const sum_prod = LocalTensor(VECCALC, f32, 8);
            const workspace_prod = LocalTensor(VECCALC, f32, 8);
            ReduceSum(sum_prod, prod_tile, workspace_prod, TILE_LENGTH);
            dot_sum = dot_sum + sum_prod[0];
            
            // Compute predictions squared sum
            const pred_sq_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
            Mul(pred_sq_tile, pred_tile, pred_tile, TILE_LENGTH);
            const sum_pred_sq = LocalTensor(VECCALC, f32, 8);
            const workspace_pred_sq = LocalTensor(VECCALC, f32, 8);
            ReduceSum(sum_pred_sq, pred_sq_tile, workspace_pred_sq, TILE_LENGTH);
            norm_p_sq_sum = norm_p_sq_sum + sum_pred_sq[0];
            
            // Compute targets squared sum
            const target_sq_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
            Mul(target_sq_tile, target_tile, target_tile, TILE_LENGTH);
            const sum_target_sq = LocalTensor(VECCALC, f32, 8);
            const workspace_target_sq = LocalTensor(VECCALC, f32, 8);
            ReduceSum(sum_target_sq, target_sq_tile, workspace_target_sq, TILE_LENGTH);
            norm_t_sq_sum = norm_t_sq_sum + sum_target_sq[0];
        }
        
        // Compute norms and loss
        const norm_p: f32 = sqrt(norm_p_sq_sum);
        const norm_t: f32 = sqrt(norm_t_sq_sum);
        const dot_product: f32 = dot_sum;
        const cosine_sim: f32 = dot_product / (norm_p * norm_t);
        const loss: f32 = 1.0 - cosine_sim;
        
        z[0] = loss;
    }
}
'''
