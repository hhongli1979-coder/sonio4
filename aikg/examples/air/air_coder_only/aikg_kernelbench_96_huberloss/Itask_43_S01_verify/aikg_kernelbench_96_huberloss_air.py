import numpy as np


KERNEL='''
def aikg_kernelbench_96_huberloss_custom(predictions: GlobalTensor<f16>, targets: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const dim: i32 = 4096;
    const tile_size: i32 = 128;
    const beta: f16 = 1.0;
    const half: f16 = 0.5;
    const used_cores: i32 = 1;

    const block_idx: i32 = GetBlockIdx();
    if block_idx < used_cores {
        mut total_loss: f16 = 0.0;

        // 定义 VECCALC 缓冲区
        const diff_tile = LocalTensor(VECCALC, f16, tile_size);
        const abs_diff_tile = LocalTensor(VECCALC, f16, tile_size);
        const diff_sq_tile = LocalTensor(VECCALC, f16, tile_size);
        const sq_part_tile = LocalTensor(VECCALC, f16, tile_size);
        const lin_part_tile = LocalTensor(VECCALC, f16, tile_size);
        const mask_tile = LocalTensor(VECCALC, u8, tile_size);
        const loss_tile = LocalTensor(VECCALC, f16, tile_size);
        const half_tile_buf = LocalTensor(VECCALC, f16, tile_size);
        const beta_tile_buf = LocalTensor(VECCALC, f16, tile_size);

        // 用于 ReduceSum
        const sum_tensor = LocalTensor(VECCALC, f16, 8);
        const workspace = LocalTensor(VECCALC, f16, 16);

        for tile_idx in 0..dim by tile_size {
            const offset: i32 = tile_idx;
            const pred_tile = LocalTensor(VECIN, predictions, tile_size, offset, tile_size, 1);
            const target_tile = LocalTensor(VECIN, targets, tile_size, offset, tile_size, 1);

            // 计算 diff
            Sub(diff_tile, pred_tile, target_tile, tile_size);

            // 计算 abs_diff
            Abs(abs_diff_tile, diff_tile, tile_size);

            // 计算 diff_sq
            Mul(diff_sq_tile, diff_tile, diff_tile, tile_size);

            // 创建 half_tile 并计算 sq_part
            Duplicate(half_tile_buf, half, tile_size);
            Mul(sq_part_tile, diff_sq_tile, half_tile_buf, tile_size);

            // 计算 lin_part
            Sub(lin_part_tile, abs_diff_tile, half_tile_buf, tile_size);

            // 创建 beta_tile 并生成 mask
            Duplicate(beta_tile_buf, beta, tile_size);
            Compare(mask_tile, abs_diff_tile, beta_tile_buf, "LT", tile_size);

            // 选择 loss
            Select(loss_tile, mask_tile, sq_part_tile, lin_part_tile, "SEL_MODE_0", tile_size);

            // 求和并累加
            ReduceSum(sum_tensor, loss_tile, workspace, tile_size);
            const tile_sum: f16 = sum_tensor[0];
            total_loss = total_loss + tile_sum;
        }

        const total_elements: f16 = (f16)(dim);
        const avg_loss: f16 = total_loss / total_elements;
        z[0] = avg_loss;
    }
}
'''
