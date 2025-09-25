import numpy as np


KERNEL='''
def aikg_kernelbench_52_argmin_over_a_dimension_custom(x : GlobalTensor<f32>, z : GlobalTensor<u32>) {
    const BATCH_SIZE : i32 = 16;
    const DIM1 : i32 = 256;
    const DIM2 : i32 = 256;
    const TILE_LEN : i32 = 128;
    
    const block_idx : i32 = GetBlockIdx();
    const used_cores : i32 = BATCH_SIZE;
    if block_idx < used_cores {
        const batch_offset : i32 = block_idx * DIM1 * DIM2;
        for j_start in 0..DIM2 by TILE_LEN {
            mut tile_len : i32 = TILE_LEN;
            if j_start + TILE_LEN > DIM2 {
                tile_len = DIM2 - j_start;
            }
            const min_values = LocalTensor(VECCALC, f32, TILE_LEN);
            const min_indices = LocalTensor(VECCALC, u32, TILE_LEN);
            
            for row in 0..DIM1 {
                const row_offset = batch_offset + row * DIM2;
                const row_tile = LocalTensor(VECIN, x, tile_len, row_offset + j_start, TILE_LEN, 1);
                
                for j_local in 0..tile_len {
                    const value = row_tile[j_local];
                    if row == 0 {
                        min_values[j_local] = value;
                        min_indices[j_local] = row;
                    } else {
                        if value < min_values[j_local] {
                            min_values[j_local] = value;
                            min_indices[j_local] = row;
                        }
                    }
                }
            }
            
            const z_tile = LocalTensor(VECOUT, z, tile_len, block_idx * DIM2 + j_start, TILE_LEN, 1);
            for j_local in 0..tile_len {
                z_tile[j_local] = min_indices[j_local];
            }
        }
    }
}
'''
