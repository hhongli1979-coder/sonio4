import numpy as np


air_code='''
def aikg_kernelbench_94_mseloss(predictions: GlobalTensor<f16>, targets: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const blockIdx = GetBlockIdx();
    const USED_CORES: i32 = 1;
    const TILE_LENGTH: i32 = 128;
    const REP: i32 = 32; // 4096 / 128 = 32
    if blockIdx < USED_CORES {
        mut total_sum: f32 = 0.0;
        for i in REP {
            const offset = i * TILE_LENGTH;
            const pred_tile = LocalTensor(VECIN, predictions, TILE_LENGTH, offset);
            const target_tile = LocalTensor(VECIN, targets, TILE_LENGTH, offset);
            const diff_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Sub(diff_tile, pred_tile, target_tile, TILE_LENGTH);
            const squared_diff_tile = LocalTensor(VECCALC, f16, TILE_LENGTH);
            Mul(squared_diff_tile, diff_tile, diff_tile, TILE_LENGTH);
            const sum_tile = LocalTensor(VECCALC, f16, 16);
            const workspace = LocalTensor(VECCALC, f16, 16);
            ReduceSum(sum_tile, squared_diff_tile, workspace, TILE_LENGTH);
            const tile_sum_val: f32 = (f32)sum_tile[0];
            total_sum = total_sum + tile_sum_val;
        }
        const mean_loss: f32 = total_sum / 4096.0;
        z[0] = (f16)mean_loss;
    }
}
'''
