import numpy as np


air_code='''
def aikg_kernelbench_91_cumsum_reverse(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 128;
    const inner_val: i32 = 4096;
    const tile_len: i32 = 128;
    const num_tiles: i32 = inner_val / tile_len;
    const USED_CORES: i32 = 16;
    const rows_per_core: i32 = batch_size / USED_CORES;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        for local_row in rows_per_core {
            const row_idx: i32 = blockIdx * rows_per_core + local_row;
            mut running_sum: f32 = 0.0;
            for j_rev in num_tiles {
                const j: i32 = num_tiles - 1 - j_rev;
                const offset: i32 = row_idx * inner_val + j * tile_len;
                const x_local = LocalTensor(VECIN, x, tile_len, offset);
                const x_tmp = LocalTensor(VECCALC, f32, tile_len);
                Add(x_tmp, x_local, 0.0, tile_len);
                const x_reversed = LocalTensor(VECCALC, f32, tile_len);
                for k in tile_len {
                    const rev_k: i32 = tile_len - 1 - k;
                    x_reversed[k] = x_tmp[rev_k];
                }
                const cumsum_local = LocalTensor(VECCALC, f32, tile_len);
                const lastRow_local = LocalTensor(VECCALC, f32, tile_len);
                CumSum(cumsum_local, lastRow_local, x_reversed, (1, tile_len));
                const cumsum_with_prev = LocalTensor(VECCALC, f32, tile_len);
                Add(cumsum_with_prev, cumsum_local, running_sum, tile_len);
                running_sum = running_sum + cumsum_local[tile_len - 1];
                const z_reversed = LocalTensor(VECCALC, f32, tile_len);
                for k in tile_len {
                    const rev_k: i32 = tile_len - 1 - k;
                    z_reversed[k] = cumsum_with_prev[rev_k];
                }
                const z_local = LocalTensor(VECOUT, z, tile_len, offset);
                Add(z_local, z_reversed, 0.0, tile_len);
            }
        }
    }
}
'''
