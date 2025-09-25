import numpy as np


KERNEL='''
def tripletmarginloss_custom(anchor: GlobalTensor<f16>, positive: GlobalTensor<f16>, negative: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 128;
    const dim1: i32 = 4096;
    const tile_size: i32 = 128;
    const margin: f32 = 1.0;
    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = 1;
    if block_idx < used_cores {
        mut total_loss: f32 = 0.0;
        const anchor_tile_f32 = LocalTensor(VECCALC, f32, tile_size);
        const positive_tile_f32 = LocalTensor(VECCALC, f32, tile_size);
        const negative_tile_f32 = LocalTensor(VECCALC, f32, tile_size);
        const diff_ap_tile = LocalTensor(VECCALC, f32, tile_size);
        const diff_an_tile = LocalTensor(VECCALC, f32, tile_size);
        const sq_ap_tile = LocalTensor(VECCALC, f32, tile_size);
        const sq_an_tile = LocalTensor(VECCALC, f32, tile_size);
        const sum_tensor = LocalTensor(VECCALC, f32, 8);
        const workspace = LocalTensor(VECCALC, f32, 8);
        for batch_idx in 0..batch_size {
            mut d_ap_sq: f32 = 0.0;
            mut d_an_sq: f32 = 0.0;
            for tile_idx in 0..(dim1 / tile_size) {
                const offset: i32 = batch_idx * dim1 + tile_idx * tile_size;
                const anchor_tile_f16 = LocalTensor(VECIN, anchor, tile_size, offset, tile_size, 1);
                const positive_tile_f16 = LocalTensor(VECIN, positive, tile_size, offset, tile_size, 1);
                const negative_tile_f16 = LocalTensor(VECIN, negative, tile_size, offset, tile_size, 1);
                Cast(anchor_tile_f32, anchor_tile_f16, "Enum::RoundMode::CAST_NONE", tile_size);
                Cast(positive_tile_f32, positive_tile_f16, "Enum::RoundMode::CAST_NONE", tile_size);
                Cast(negative_tile_f32, negative_tile_f16, "Enum::RoundMode::CAST_NONE", tile_size);
                Sub(diff_ap_tile, anchor_tile_f32, positive_tile_f32, tile_size);
                Mul(sq_ap_tile, diff_ap_tile, diff_ap_tile, tile_size);
                ReduceSum(sum_tensor, sq_ap_tile, workspace, tile_size);
                const sum_val_ap: f32 = sum_tensor[0];
                d_ap_sq = d_ap_sq + sum_val_ap;
                Sub(diff_an_tile, anchor_tile_f32, negative_tile_f32, tile_size);
                Mul(sq_an_tile, diff_an_tile, diff_an_tile, tile_size);
                ReduceSum(sum_tensor, sq_an_tile, workspace, tile_size);
                const sum_val_an: f32 = sum_tensor[0];
                d_an_sq = d_an_sq + sum_val_an;
            }
            const d_ap: f32 = sqrt(d_ap_sq);
            const d_an: f32 = sqrt(d_an_sq);
            const loss_val: f32 = margin + d_ap - d_an;
            const zero: f32 = 0.0;
            mut loss_clipped: f32 = loss_val;
            if loss_val < zero {
                loss_clipped = zero;
            }
            total_loss = total_loss + loss_clipped;
        }
        const avg_loss: f32 = total_loss / (f32)(batch_size);
        const avg_loss_tensor_f32 = LocalTensor(VECCALC, f32, 1);
        avg_loss_tensor_f32[0] = avg_loss;
        const avg_loss_tensor_f16 = LocalTensor(VECCALC, f16, 1);
        Cast(avg_loss_tensor_f16, avg_loss_tensor_f32, "Enum::RoundMode::CAST_NONE", 1);
        z[0] = avg_loss_tensor_f16[0];
    }
}
'''
