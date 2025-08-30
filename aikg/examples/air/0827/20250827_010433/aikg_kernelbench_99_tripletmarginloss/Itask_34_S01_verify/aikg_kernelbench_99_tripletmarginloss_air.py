import numpy as np


air_code='''
def triplet_margin_loss_custom(anchor: GlobalTensor<f16>, positive: GlobalTensor<f16>, negative: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch_size: i32 = 128;
        const vector_len: i32 = 4096;
        const TILE_LENGTH: i32 = 128;
        const tiles_per_vector: i32 = vector_len / TILE_LENGTH; // 32
        
        mut total_loss: f32 = 0.0;
        
        for sample_idx in batch_size {
            mut sum_sq_ap: f32 = 0.0;
            mut sum_sq_an: f32 = 0.0;
            
            for tile_idx in tiles_per_vector {
                const offset = sample_idx * vector_len + tile_idx * TILE_LENGTH;
                const anchor_tile = LocalTensor(VECIN, anchor, TILE_LENGTH, offset);
                const positive_tile = LocalTensor(VECIN, positive, TILE_LENGTH, offset);
                const negative_tile = LocalTensor(VECIN, negative, TILE_LENGTH, offset);
                
                // Compute diff_ap and accumulate squared sum
                const diff_ap_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
                Sub(diff_ap_tile, anchor_tile, positive_tile, TILE_LENGTH);
                const square_ap_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
                Mul(square_ap_tile, diff_ap_tile, diff_ap_tile, TILE_LENGTH);
                const tile_sum_ap = LocalTensor(VECCALC, f16, 16);
                const workspace_ap = LocalTensor(VECCALC, f16, 16);
                ReduceSum(tile_sum_ap, square_ap_tile, workspace_ap, TILE_LENGTH);
                sum_sq_ap = sum_sq_ap + (f32)tile_sum_ap[0];
                
                // Compute diff_an and accumulate squared sum
                const diff_an_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
                Sub(diff_an_tile, anchor_tile, negative_tile, TILE_LENGTH);
                const square_an_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
                Mul(square_an_tile, diff_an_tile, diff_an_tile, TILE_LENGTH);
                const tile_sum_an = LocalTensor(VECCALC, f16, 16);
                const workspace_an = LocalTensor(VECCALC, f16, 16);
                ReduceSum(tile_sum_an, square_an_tile, workspace_an, TILE_LENGTH);
                sum_sq_an = sum_sq_an + (f32)tile_sum_an[0];
            }
            
            const distance_ap: f32 = sqrt(sum_sq_ap);
            const distance_an: f32 = sqrt(sum_sq_an);
            const margin: f32 = 1.0;
            const loss_val: f32 = max(0.0, distance_ap - distance_an + margin);
            total_loss = total_loss + loss_val;
        }
        
        const mean_loss: f32 = total_loss / (f32)batch_size;
        const mean_loss_f16: f16 = mean_loss;
        z[0] = mean_loss_f16;
    }
}
'''
