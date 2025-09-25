import numpy as np


KERNEL='''
def argmax_over_a_dimension_custom(x: GlobalTensor<f32>, z: GlobalTensor<u32>) {
    const batch_size: i32 = 16;
    const dim1: i32 = 256;
    const dim2: i32 = 256;
    const TILE: i32 = 128;
    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = batch_size;

    if block_idx < used_cores {
        const batch_offset: i32 = block_idx * dim1 * dim2;
        const output_offset: i32 = block_idx * dim2;

        for tile_start in 0..dim2 by TILE {
            const tile_len: i32 = TILE;
            const output_tile_offset: i32 = output_offset + tile_start;
            const output_tile = LocalTensor(VECOUT, z, tile_len, output_tile_offset, tile_len, 1);
            const max_values = LocalTensor(VECCALC, f32, tile_len);

            for row in 0..dim1 {
                const row_offset: i32 = batch_offset + row * dim2 + tile_start;
                const input_tile = LocalTensor(VECIN, x, tile_len, row_offset, tile_len, 1);

                for idx in 0..tile_len {
                    const value: f32 = input_tile[idx];
                    if row == 0 {
                        max_values[idx] = value;
                        output_tile[idx] = (u32)(row);
                    } else {
                        if value > max_values[idx] {
                            max_values[idx] = value;
                            output_tile[idx] = (u32)(row);
                        }
                    }
                }
            }
        }
    }
}
'''
