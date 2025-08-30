import numpy as np


air_code='''
def aikg_kernelbench_49_max_reduction_over_a_dimension(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch_size: i32 = 16;
        const dim1: i32 = 256;
        const dim2: i32 = 256;
        for batch in batch_size {
            const max_buffer = LocalTensor(VECCALC, f32, dim2);
            Duplicate(max_buffer, -10000000000.0, dim2);
            for row in dim1 {
                const offset = batch * dim1 * dim2 + row * dim2;
                const row_data = LocalTensor(VECIN, x, dim2, offset);
                Max(max_buffer, max_buffer, row_data, dim2);
            }
            const out_offset = batch * dim2;
            const z_out = LocalTensor(VECOUT, z, dim2, out_offset);
            Add(z_out, max_buffer, 0.0, dim2);
        }
    }
}
'''
