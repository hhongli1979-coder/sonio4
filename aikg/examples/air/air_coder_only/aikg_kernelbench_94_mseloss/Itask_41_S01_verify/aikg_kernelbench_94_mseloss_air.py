import numpy as np


KERNEL='''
def mseloss_custom(predictions: GlobalTensor<f16>, targets: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const dim0: i32 = 1;
    const dim1: i32 = 4096;
    const tile_size: i32 = 128;
    const total_elements: i32 = dim0 * dim1;
    const num_tiles: i32 = total_elements / tile_size;
    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = 1;
    if block_idx < used_cores {
        const pred_f32_tile = LocalTensor(VECCALC, f32, tile_size);
        const target_f32_tile = LocalTensor(VECCALC, f32, tile_size);
        const diff_tile = LocalTensor(VECCALC, f32, tile_size);
        const sq_diff_tile = LocalTensor(VECCALC, f32, tile_size);
        const sum_tensor = LocalTensor(VECCALC, f32, 8);
        const workspace = LocalTensor(VECCALC, f32, 8);
        mut total_sq_sum: f32 = 0.0;
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = tile_idx * tile_size;
            const pred_tile_f16 = LocalTensor(VECIN, predictions, tile_size, offset, tile_size, 1);
            const target_tile_f16 = LocalTensor(VECIN, targets, tile_size, offset, tile_size, 1);
            Cast(pred_f32_tile, pred_tile_f16, "Enum::RoundMode::CAST_NONE", tile_size);
            Cast(target_f32_tile, target_tile_f16, "Enum::RoundMode::CAST_NONE", tile_size);
            Sub(diff_tile, pred_f32_tile, target_f32_tile, tile_size);
            Mul(sq_diff_tile, diff_tile, diff_tile, tile_size);
            ReduceSum(sum_tensor, sq_diff_tile, workspace, tile_size);
            const tile_sum: f32 = sum_tensor[0];
            total_sq_sum = total_sq_sum + tile_sum;
        }
        const mean_val_f32: f32 = total_sq_sum / (f32)(total_elements);
        const mean_val_f16: f16 = (f16)(mean_val_f32);
        z[0] = mean_val_f16;
    }
}
'''
