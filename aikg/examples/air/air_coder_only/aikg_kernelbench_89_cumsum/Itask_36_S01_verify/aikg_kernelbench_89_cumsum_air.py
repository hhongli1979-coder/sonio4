import numpy as np


KERNEL='''
def aikg_kernelbench_89_cumsum_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 8;
    const seq_len: i32 = 128;
    const block_idx = GetBlockIdx();
    const used_cores: i32 = 8;
    if block_idx < used_cores {
        const offset: i32 = block_idx * seq_len;
        const x_local = LocalTensor(VECIN, x, seq_len, offset, seq_len, 1);
        const z_local = LocalTensor(VECOUT, z, seq_len, offset, seq_len, 1);
        const last_row_local = LocalTensor(VECCALC, f32, seq_len);
        CumSum(z_local, last_row_local, x_local, (1, seq_len));
    }
}
'''
