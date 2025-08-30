import numpy as np


air_code='''
def aikg_kernelbench_100_hingeloss(predictions: GlobalTensor<f32>, targets: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    
    if blockIdx < USED_CORES {
        mut total_sum: f32 = 0.0;
        const offset: i32 = 0;
        
        const pred_tile = LocalTensor(VECIN, predictions, TILE_LENGTH, offset);
        const target_tile = LocalTensor(VECIN, targets, TILE_LENGTH, offset);
        
        const product_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
        Mul(product_tile, pred_tile, target_tile, TILE_LENGTH);
        
        const loss_temp_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
        Sub(loss_temp_tile, 1.0, product_tile, TILE_LENGTH);
        
        const loss_clipped_tile = LocalTensor(VECCALC, f32, TILE_LENGTH);
        Relu(loss_clipped_tile, loss_temp_tile, TILE_LENGTH);
        
        const tile_sum = LocalTensor(VECCALC, f32, 8);
        const workspace = LocalTensor(VECCALC, f32, 8);
        ReduceSum(tile_sum, loss_clipped_tile, workspace, TILE_LENGTH);
        
        const sum_val: f32 = tile_sum[0];
        total_sum = total_sum + sum_val;
        
        const mean_loss: f32 = total_sum / 128.0;
        z[0] = mean_loss;
    }
}
'''
