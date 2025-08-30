import numpy as np


air_code='''
def min_reduction_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch_size: i32 = 16;
        const dim1: i32 = 128;
        const dim2: i32 = 128;
        for batch in batch_size {
            for j in dim2 {
                mut min_val: f32 = 1000000000.0;
                for i in dim1 {
                    const offset: i32 = batch * dim1 * dim2 + i * dim2 + j;
                    const val: f32 = x[offset];
                    min_val = min(min_val, val);
                }
                const out_offset: i32 = batch * dim2 + j;
                z[out_offset] = min_val;
            }
        }
    }
}
'''
