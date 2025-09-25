import numpy as np


KERNEL='''
def aikg_kernelbench_96_huberloss_custom(predictions: GlobalTensor<f16>, targets: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const N: i32 = 4096;
    const tile_size: i32 = 128;
    const used_cores: i32 = 1;
    const beta: f16 = (f16)1.0;
    const half_beta: f16 = (f16)0.5;
    const zero: f16 = (f16)0.0;
    const block_idx: i32 = GetBlockIdx();
    if block_idx < used_cores {
        mut total_loss: f16 = zero;
        const diff_tile = LocalTensor(VECCALC, f16, tile_size);
        const abs_diff_tile = LocalTensor(VECCALC, f16, tile_size);
        const square_tile = LocalTensor(VECCALC, f16, tile_size);
        const beta_tile = LocalTensor(VECCALC, f16, tile_size);
        const half_beta_tile = LocalTensor(VECCALC, f16, tile_size);
        const loss1_tile = LocalTensor(VECCALC, f16, tile_size);
        const loss2_tile = LocalTensor(VECCALC, f16, tile_size);
        const mask_tile = LocalTensor(VECCALC, u8, tile_size);
        const loss_tile = LocalTensor(VECCALC, f16, tile_size);
        const sum_tensor = LocalTensor(VECCALC, f16, 16);
        const workspace = LocalTensor(VECCALC, f16, 16);
        for tile_idx in 0..N by tile_size {
            const predictions_tile = LocalTensor(VECIN, predictions, tile_size, tile_idx, tile_size, 1);
            const targets_tile = LocalTensor(VECIN, targets, tile_size, tile_idx, tile_size, 1);
            Sub(diff_tile, predictions_tile, targets_tile, tile_size);
            Abs(abs_diff_tile, diff_tile, tile_size);
            Mul(square_tile, diff_tile, diff_tile, tile_size);
            Duplicate(beta_tile, beta, tile_size);
            Duplicate(half_beta_tile, half_beta, tile_size);
            Mul(loss1_tile, square_tile, half_beta_tile, tile_size);
            Div(loss1_tile, loss1_tile, beta_tile, tile_size);
            Sub(loss2_tile, abs_diff_tile, half_beta_tile, tile_size);
            Compare(mask_tile, abs_diff_tile, beta_tile, LT, tile_size);
            Select(loss_tile, mask_tile, loss1_tile, loss2_tile, SEL_MODE_0, tile_size);
            ReduceSum(sum_tensor, loss_tile, workspace, tile_size);
            const tile_loss: f16 = sum_tensor[0];
            total_loss = total_loss + tile_loss;
        }
        const avg_loss: f16 = total_loss / (f16)N;
        z[0] = avg_loss;
    }
}
'''
