import numpy as np


air_code='''
def aikg_kernelbench_89_cumsum(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 8;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const sample_idx: i32 = blockIdx;
        const offset: i32 = sample_idx * 128;
        const x_local = LocalTensor(VECIN, x, 128, offset);
        const x_tmp = LocalTensor(VECCALC, f32, 128);
        Add(x_tmp, x_local, 0.0, 128);
        const cumsum_out = LocalTensor(VECCALC, f32, 128);
        const lastRow = LocalTensor(VECCALC, f32, 128);
        CumSum(cumsum_out, lastRow, x_tmp, (1, 128));
        const z_local = LocalTensor(VECOUT, z, 128, offset);
        Add(z_local, cumsum_out, 0.0, 128);
    }
}
'''
