import numpy as np


KERNEL='''
def aikg_kernelbench_96_huberloss_custom(predictions: GlobalTensor<f16>, targets: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const total_size: i32 = 4096;
    const tile_size: i32 = 128;
    const num_tiles: i32 = total_size / tile_size;
    const used_cores: i32 = 1;
    const block_idx: i32 = GetBlockIdx();
    if block_idx < used_cores {
        const beta_val: f16 = (f16)1.0;
        const half_val: f16 = (f16)0.5;
        const half_beta_val: f16 = half_val * beta_val;
        
        const beta_tile = LocalTensor(VECCALC, f16, tile_size);
        const half_tile = LocalTensor(VECCALC, f16, tile_size);
        const half_beta_tile = LocalTensor(VECCALC, f16, tile_size);
        Duplicate(beta_tile, beta_val, tile_size);
        Duplicate(half_tile, half_val, tile_size);
        Duplicate(half_beta_tile, half_beta_val, tile_size);
        
        const diff_tile = LocalTensor(VECCALC, f16, tile_size);
        const abs_diff_tile = LocalTensor(VECCALC, f16, tile_size);
        const diff_sq_tile = LocalTensor(VECCALC, f16, tile_size);
        const loss1_tile = LocalTensor(VECCALC, f16, tile_size);
        const loss2_tile = LocalTensor(VECCALC, f16, tile_size);
        const mask_tile = LocalTensor(VECCALC, u8, tile_size);
        const loss_tile = LocalTensor(VECCALC, f16, tile_size);
        
        const sum_temp = LocalTensor(VECCALC, f16, 1);
        const sum_workspace = LocalTensor(VECCALC, f16, 16);
        
        mut total_loss: f16 = (f16)0.0;
        
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = tile_idx * tile_size;
            const pred_tile = LocalTensor(VECIN, predictions, tile_size, offset, tile_size, 1);
            const target_tile = LocalTensor(VECIN, targets, tile_size, offset, tile_size, 1);
            
            Sub(diff_tile, pred_tile, target_tile, tile_size);
            Abs(abs_diff_tile, diff_tile, tile_size);
            
            Mul(diff_sq_tile, diff_tile, diff_tile, tile_size);
            Mul(loss1_tile, diff_sq_tile, half_tile, tile_size);
            Div(loss1_tile, loss1_tile, beta_tile, tile_size);
            
            Sub(loss2_tile, abs_diff_tile, half_beta_tile, tile_size);
            
            Compare(mask_tile, abs_diff_tile, beta_tile, "Enum::LT", tile_size);
            Select(loss_tile, mask_tile, loss1_tile, loss2_tile, "Enum::SEL_MODE_0", tile_size);
            
            ReduceSum(sum_temp, loss_tile, sum_workspace, tile_size);
            total_loss = total_loss + sum_temp[0];
        }
        
        const avg_loss: f16 = total_loss / (f16)total_size;
        z[0] = avg_loss;
    }
}
'''
