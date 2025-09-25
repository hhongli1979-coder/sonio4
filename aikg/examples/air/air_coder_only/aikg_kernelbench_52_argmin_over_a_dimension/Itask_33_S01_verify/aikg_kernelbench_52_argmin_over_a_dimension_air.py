import numpy as np


KERNEL='''
def aikg_kernelbench_52_argmin_over_a_dimension_custom(x: GlobalTensor<f32>, z: GlobalTensor<u32>) {
    const batch_size: i32 = 16;
    const dim1: i32 = 256;
    const dim2: i32 = 256;
    const TILE_LEN: i32 = 128;
    const num_tiles: i32 = (dim2 + TILE_LEN - 1) / TILE_LEN;
    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = batch_size;
    if block_idx < used_cores {
        const batch_offset: i32 = block_idx * dim1 * dim2;
        for tile_idx in 0..num_tiles by 1 {
            const j_start: i32 = tile_idx * TILE_LEN;
            mut j_end: i32 = j_start + TILE_LEN;
            if j_end > dim2 {
                j_end = dim2;
            }
            const tile_len: i32 = j_end - j_start;
            const z_tile = LocalTensor(VECOUT, z, tile_len, block_idx * dim2 + j_start, tile_len, 1);
            const min_vals = LocalTensor(VECCALC, f32, tile_len);
            const min_idxs = LocalTensor(VECCALC, u32, tile_len);
            for i in 0..dim1 by 1 {
                const row_offset: i32 = batch_offset + i * dim2 + j_start;
                const x_tile = LocalTensor(VECIN, x, tile_len, row_offset, tile_len, 1);
                for j in 0..tile_len by 1 {
                    const value: f32 = x_tile[j];
                    if i == 0 {
                        min_vals[j] = value;
                        min_idxs[j] = 0;
                    } else {
                        if value < min_vals[j] {
                            min_vals[j] = value;
                            min_idxs[j] = i;
                        }
                    }
                }
            }
            for j in 0..tile_len by 1 {
                z_tile[j] = min_idxs[j];
            }
        }
    }
}
'''
