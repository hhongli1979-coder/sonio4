import numpy as np


KERNEL='''
def aikg_kernelbench_48_mean_reduction_over_a_dimension_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const dim1: i32 = 128;
    const dim2: i32 = 128;
    const block_idx = GetBlockIdx();
    const used_cores: i32 = 16;
    if block_idx < used_cores {
        const batch_idx: i32 = block_idx;
        const z_tile = LocalTensor(VECOUT, z, dim2, batch_idx * dim2, dim2, 1);
        const sum_tensor = LocalTensor(VECCALC, f32, dim2);
        Duplicate(sum_tensor, 0.0, dim2);
        for dim1_idx in 0..dim1 by 1 {
            const input_offset: i32 = batch_idx * dim1 * dim2 + dim1_idx * dim2;
            const x_tile = LocalTensor(VECIN, x, dim2, input_offset, dim2, 1);
            Add(sum_tensor, sum_tensor, x_tile, dim2);
        }
        const divisor_tensor = LocalTensor(VECCALC, f32, dim2);
        Duplicate(divisor_tensor, (f32)(dim1), dim2);
        Div(z_tile, sum_tensor, divisor_tensor, dim2);
    }
}
'''
