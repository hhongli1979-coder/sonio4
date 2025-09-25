import numpy as np


KERNEL='''
def cosinesimilarityloss_custom(predictions: GlobalTensor<f32>, targets: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 1;
    const vector_len: i32 = 4096;
    const tile_size: i32 = 128;
    const used_cores: i32 = 1;
    const block_idx: i32 = GetBlockIdx();
    if block_idx < used_cores {
        mut dot_sum: f32 = 0.0;
        mut norm_p_sq_sum: f32 = 0.0;
        mut norm_t_sq_sum: f32 = 0.0;
        const product_tile = LocalTensor(VECCALC, f32, tile_size);
        const sq_p_tile = LocalTensor(VECCALC, f32, tile_size);
        const sq_t_tile = LocalTensor(VECCALC, f32, tile_size);
        const sum_temp = LocalTensor(VECCALC, f32, 8);
        const workspace = LocalTensor(VECCALC, f32, 8);
        for tile_idx in 0..vector_len by tile_size {
            const offset = tile_idx;
            const pred_tile = LocalTensor(VECIN, predictions, tile_size, offset, tile_size, 1);
            const targ_tile = LocalTensor(VECIN, targets, tile_size, offset, tile_size, 1);
            Mul(product_tile, pred_tile, targ_tile, tile_size);
            ReduceSum(sum_temp, product_tile, workspace, tile_size);
            const dot_part: f32 = sum_temp[0];
            dot_sum = dot_sum + dot_part;
            Mul(sq_p_tile, pred_tile, pred_tile, tile_size);
            ReduceSum(sum_temp, sq_p_tile, workspace, tile_size);
            const norm_p_part: f32 = sum_temp[0];
            norm_p_sq_sum = norm_p_sq_sum + norm_p_part;
            Mul(sq_t_tile, targ_tile, targ_tile, tile_size);
            ReduceSum(sum_temp, sq_t_tile, workspace, tile_size);
            const norm_t_part: f32 = sum_temp[0];
            norm_t_sq_sum = norm_t_sq_sum + norm_t_part;
        }
        const norm_p: f32 = sqrt(norm_p_sq_sum);
        const norm_t: f32 = sqrt(norm_t_sq_sum);
        const cosine_sim: f32 = dot_sum / (norm_p * norm_t);
        const one: f32 = 1.0;
        const loss: f32 = one - cosine_sim;
        z[0] = loss;
    }
}
'''
