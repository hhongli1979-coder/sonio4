import numpy as np


air_code='''
def aikg_kernelbench_51_argmax_over_a_dimension(x: GlobalTensor<f32>, z: GlobalTensor<u32>) {
    const USED_CORES: i32 = 16;
    const blockIdx = GetBlockIdx();
    const dim1: i32 = 256;
    const dim2: i32 = 256;

    if blockIdx < USED_CORES {
        const batch: i32 = blockIdx;
        const batch_offset: i32 = batch * dim1 * dim2;
        const z_offset: i32 = batch * dim2;
        const z_local = LocalTensor(VECOUT, z, dim2, z_offset);

        for col in dim2 {
            const column_data = LocalTensor(VECCALC, f32, dim1);
            for row in dim1 {
                const offset: i32 = batch_offset + row * dim2 + col;
                column_data[row] = x[offset];
            }

            mut max_val: f32 = column_data[0];
            mut max_idx: u32 = 0;
            for row in 1..dim1 {
                if column_data[row] > max_val {
                    max_val = column_data[row];
                    max_idx = row;
                }
            }
            z_local[col] = max_idx;
        }
    }
}
'''
