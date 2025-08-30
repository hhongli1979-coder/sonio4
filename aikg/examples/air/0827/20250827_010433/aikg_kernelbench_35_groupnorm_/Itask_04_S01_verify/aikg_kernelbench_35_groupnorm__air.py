import numpy as np


air_code='''
def group_norm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const BATCH: i32 = 16;
    const FEATURES: i32 = 64;
    const DIM1: i32 = 16;
    const DIM2: i32 = 16;
    const NUM_GROUPS: i32 = 8;
    const GROUP_SIZE: i32 = FEATURES / NUM_GROUPS;
    const GROUP_ELEMENTS: i32 = GROUP_SIZE * DIM1 * DIM2;
    const TOTAL_GROUPS: i32 = BATCH * NUM_GROUPS;
    const USED_CORES: i32 = 16;
    const EPS: f32 = 1e-05;

    const blockIdx = GetBlockIdx();
    const groups_per_core: i32 = TOTAL_GROUPS / USED_CORES;
    const start_group: i32 = blockIdx * groups_per_core;
    const end_group: i32 = start_group + groups_per_core;

    if blockIdx < USED_CORES {
        for idx in start_group..end_group {
            const b: i32 = idx / NUM_GROUPS;
            const g: i32 = idx % NUM_GROUPS;
            const offset = b * FEATURES * DIM1 * DIM2 + g * GROUP_ELEMENTS;

            const group_data = LocalTensor(VECIN, x, GROUP_ELEMENTS, offset);
            const calc_data = LocalTensor(VECCALC, f32, GROUP_ELEMENTS);
            Add(calc_data, group_data, 0.0, GROUP_ELEMENTS);

            const sum_vec = LocalTensor(VECCALC, f32, 8);
            const work_buf = LocalTensor(VECCALC, f32, 8);
            ReduceSum(sum_vec, calc_data, work_buf, GROUP_ELEMENTS);
            const mean_val: f32 = sum_vec[0] / (f32)GROUP_ELEMENTS;

            const diff = LocalTensor(VECCALC, f32, GROUP_ELEMENTS);
            Sub(diff, calc_data, mean_val, GROUP_ELEMENTS);

            const sq_diff = LocalTensor(VECCALC, f32, GROUP_ELEMENTS);
            Mul(sq_diff, diff, diff, GROUP_ELEMENTS);
            const var_sum_vec = LocalTensor(VECCALC, f32, 8);
            const work_buf2 = LocalTensor(VECCALC, f32, 8);
            ReduceSum(var_sum_vec, sq_diff, work_buf2, GROUP_ELEMENTS);
            const variance_val: f32 = var_sum_vec[0] / (f32)GROUP_ELEMENTS;
            const std_val: f32 = sqrt(variance_val + EPS);

            Div(diff, diff, std_val, GROUP_ELEMENTS);

            const z_local = LocalTensor(VECOUT, z, GROUP_ELEMENTS, offset);
            Add(z_local, diff, 0.0, GROUP_ELEMENTS);
        }
    }
}
'''
