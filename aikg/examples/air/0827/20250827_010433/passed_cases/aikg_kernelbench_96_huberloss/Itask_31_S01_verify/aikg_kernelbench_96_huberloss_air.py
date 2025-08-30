import numpy as np


air_code='''
def huber_loss_custom(predictions: GlobalTensor<f16>, targets: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const blockIdx = GetBlockIdx();
    const USED_CORES: i32 = 1;
    const TILE_LENGTH: i32 = 128;
    const rep: i32 = 32; // 4096 / 128 = 32
    const beta_val: f16 = (f16)1.0;
    const half_val: f16 = (f16)0.5;
    
    if blockIdx < USED_CORES {
        mut total_sum: f32 = 0.0;
        
        for i in rep {
            const offset = i * TILE_LENGTH;
            const pred_tile = LocalTensor(VECIN, predictions, TILE_LENGTH, offset);
            const target_tile = LocalTensor(VECIN, targets, TILE_LENGTH, offset);
            
            const diff_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Sub(diff_tile, pred_tile, target_tile, TILE_LENGTH);
            
            const abs_diff_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Abs(abs_diff_tile, diff_tile, TILE_LENGTH);
            
            const mask_tile = LocalTensor(VECCALC, u8, TILE_LENGTH);
            Compare(mask_tile, abs_diff_tile, beta_val, "LT", TILE_LENGTH);
            
            const diff_square_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Mul(diff_square_tile, diff_tile, diff_tile, TILE_LENGTH);
            
            const loss1_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Mul(loss1_tile, diff_square_tile, half_val, TILE_LENGTH);
            
            const loss2_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Sub(loss2_tile, abs_diff_tile, half_val, TILE_LENGTH);
            
            const loss_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Select(loss_tile, mask_tile, loss1_tile, loss2_tile, "SEL_MODE_0", TILE_LENGTH);
            
            const tile_sum = LocalTensor(VECCALC, f16, 16);
            const workspace = LocalTensor(VECCALC, f16, 16);
            ReduceSum(tile_sum, loss_tile, workspace, TILE_LENGTH);
            
            const tile_sum_val: f32 = (f32)tile_sum[0];
            total_sum = total_sum + tile_sum_val;
        }
        
        const mean_loss_f32: f32 = total_sum / 4096.0;
        const mean_loss: f16 = (f16)mean_loss_f32;
        z[0] = mean_loss;
    }
}
'''
