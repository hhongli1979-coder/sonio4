import numpy as np


KERNEL='''
def aikg_kernelbench_92_cumsum_exclusive_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 128;
    const dim1: i32 = 4096;
    const tile_len: i32 = 128;
    const num_tiles: i32 = dim1 / tile_len;
    const used_cores: i32 = 16;
    const rows_per_core: i32 = batch_size / used_cores;
    const block_idx = GetBlockIdx();
    if block_idx < used_cores {
        const start_row = block_idx * rows_per_core;
        for local_row in 0..rows_per_core by 1 {
            const row_idx = start_row + local_row;
            mut running_sum: f32 = 0.0;
            for tile_idx in 0..num_tiles by 1 {
                const offset = row_idx * dim1 + tile_idx * tile_len;
                const x_local = LocalTensor(VECIN, x, tile_len, offset, tile_len, 1);
                const cumsum_local = LocalTensor(VECCALC, f32, tile_len);
                const last_row_local = LocalTensor(VECCALC, f32, tile_len);
                CumSum(cumsum_local, last_row_local, x_local, (1, tile_len));
                const shifted_cumsum = LocalTensor(VECCALC, f32, tile_len);
                shifted_cumsum[0] = 0.0;
                for k in 1..tile_len by 1 {
                    shifted_cumsum[k] = cumsum_local[k-1];
                }
                const base_vec = LocalTensor(VECCALC, f32, tile_len);
                Duplicate(base_vec, running_sum, tile_len);
                const z_local = LocalTensor(VECOUT, z, tile_len, offset, tile_len, 1);
                Add(z_local, base_vec, shifted_cumsum, tile_len);
                running_sum = running_sum + cumsum_local[tile_len-1];
            }
        }
    }
}
'''
