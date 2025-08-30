import numpy as np


air_code='''
def mean_reduction(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 16;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch: i32 = blockIdx;
        const dim1: i32 = 128;
        const dim2: i32 = 128;
        const accumulator = LocalTensor(VECCALC, f32, dim2);
        Duplicate(accumulator, 0.0, dim2);
        for i in dim1 {
            const offset = batch * dim1 * dim2 + i * dim2;
            const x_row = LocalTensor(VECIN, x, dim2, offset);
            Add(accumulator, accumulator, x_row, dim2);
        }
        const inv_dim1: f32 = 1.0 / (f32)dim1;
        const output_offset = batch * dim2;
        const z_out = LocalTensor(VECOUT, z, dim2, output_offset);
        Mul(z_out, accumulator, inv_dim1, dim2);
    }
}
'''
