import numpy as np


KERNEL='''
def group_norm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const C: i32 = 64;
    const H: i32 = 16;
    const W: i32 = 16;
    const GROUPS: i32 = 8;
    const GROUP_SIZE: i32 = 8;
    const ELEMENTS_PER_GROUP: i32 = GROUP_SIZE * H * W;
    const TILE_LEN: i32 = 128;
    const NUM_TILES: i32 = ELEMENTS_PER_GROUP / TILE_LEN;
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = 16;
    if blockIdx < USED_CORES {
        const PAIRS_PER_CORE: i32 = (B * GROUPS) / USED_CORES;
        const start_pair: i32 = blockIdx * PAIRS_PER_CORE;
        const end_pair: i32 = start_pair + PAIRS_PER_CORE;
        const work_tensor = LocalTensor(VECCALC, f32, 8);
        const temp_sum = LocalTensor(VECCALC, f32, 8);
        const temp_sq_sum = LocalTensor(VECCALC, f32, 8);
        const sum_acc = LocalTensor(VECCALC, f32, 8);
        const sum_sq_acc = LocalTensor(VECCALC, f32, 8);
        const diff_tile = LocalTensor(VECCALC, f32, TILE_LEN);
        const sq_tile = LocalTensor(VECCALC, f32, TILE_LEN);
        const scalar_vec = LocalTensor(VECCALC, f32, TILE_LEN);
        for pair_idx in start_pair..end_pair by 1 {
            const batch: i32 = pair_idx / GROUPS;
            const group: i32 = pair_idx % GROUPS;
            const base_offset: i32 = batch * (C * H * W) + group * GROUP_SIZE * H * W;
            Duplicate(sum_acc, 0.0, 8);
            for tile_idx in 0..NUM_TILES by 1 {
                const offset: i32 = base_offset + tile_idx * TILE_LEN;
                const x_tile = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
                ReduceSum(temp_sum, x_tile, work_tensor, TILE_LEN);
                sum_acc[0] = sum_acc[0] + temp_sum[0];
            }
            const mean_val: f32 = sum_acc[0] / (f32)(ELEMENTS_PER_GROUP);
            Duplicate(sum_sq_acc, 0.0, 8);
            for tile_idx in 0..NUM_TILES by 1 {
                const offset: i32 = base_offset + tile_idx * TILE_LEN;
                const x_tile = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
                Duplicate(scalar_vec, mean_val, TILE_LEN);
                Sub(diff_tile, x_tile, scalar_vec, TILE_LEN);
                Mul(sq_tile, diff_tile, diff_tile, TILE_LEN);
                ReduceSum(temp_sq_sum, sq_tile, work_tensor, TILE_LEN);
                sum_sq_acc[0] = sum_sq_acc[0] + temp_sq_sum[0];
            }
            const variance_val: f32 = sum_sq_acc[0] / (f32)(ELEMENTS_PER_GROUP);
            const std_val: f32 = sqrt(variance_val + (f32)(1e-05));
            for tile_idx in 0..NUM_TILES by 1 {
                const offset: i32 = base_offset + tile_idx * TILE_LEN;
                const x_tile = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
                const z_tile = LocalTensor(VECOUT, z, TILE_LEN, offset, TILE_LEN, 1);
                Duplicate(scalar_vec, mean_val, TILE_LEN);
                Sub(z_tile, x_tile, scalar_vec, TILE_LEN);
                Duplicate(scalar_vec, std_val, TILE_LEN);
                Div(z_tile, z_tile, scalar_vec, TILE_LEN);
            }
        }
    }
}
'''
