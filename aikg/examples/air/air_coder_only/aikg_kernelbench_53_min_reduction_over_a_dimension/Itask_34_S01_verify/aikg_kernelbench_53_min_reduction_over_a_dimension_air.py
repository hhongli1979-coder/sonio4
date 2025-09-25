import numpy as np


KERNEL='''
def min_reduction_over_a_dimension_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const dim1: i32 = 128;
    const dim2: i32 = 128;
    const block_idx: i32 = GetBlockIdx();
    if block_idx < batch_size {
        const batch_idx: i32 = block_idx;
        const min_vals = LocalTensor(VECCALC, f32, dim2);
        const zero_buf = LocalTensor(VECCALC, f32, dim2);
        Duplicate(zero_buf, 0.0, dim2);
        const offset_j0: i32 = batch_idx * dim1 * dim2 + 0 * dim2;
        const temp_j0 = LocalTensor(VECIN, x, dim2, offset_j0, dim2, 1);
        Add(min_vals, temp_j0, zero_buf, dim2);
        for j in 1..dim1 {
            const offset_j: i32 = batch_idx * dim1 * dim2 + j * dim2;
            const temp_j = LocalTensor(VECIN, x, dim2, offset_j, dim2, 1);
            Min(min_vals, min_vals, temp_j, dim2);
        }
        const z_offset: i32 = batch_idx * dim2;
        const z_tile = LocalTensor(VECOUT, z, dim2, z_offset, dim2, 1);
        Add(z_tile, min_vals, zero_buf, dim2);
    }
}
'''
