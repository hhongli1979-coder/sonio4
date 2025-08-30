import numpy as np


air_code='''
def aikg_kernelbench_90_cumprod(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const inner_val: i32 = 4096;
    const tile_len: i32 = 128;
    const num_tiles: i32 = inner_val / tile_len; // 32
    const total_rows: i32 = 128;
    const USED_CORES: i32 = 16;
    const rows_per_core: i32 = total_rows / USED_CORES; // 8
    const blockIdx = GetBlockIdx();

    if blockIdx < USED_CORES {
        const start_row = blockIdx * rows_per_core;
        for local_row in rows_per_core {
            const row_idx = start_row + local_row;
            mut running_product: f32 = 1.0;

            for j in num_tiles {
                const offset = row_idx * inner_val + j * tile_len;
                // Load input data
                const x_local = LocalTensor(VECIN, x, tile_len, offset);
                const data = LocalTensor(VECCALC, f32, tile_len);
                Add(data, x_local, 0.0, tile_len); // Copy to VECCALC

                // Compute cumulative product within the tile
                for k in 1..tile_len {
                    data[k] = data[k-1] * data[k];
                }

                // Scale by running product
                Mul(data, data, running_product, tile_len);

                // Update running product
                running_product = data[tile_len - 1];

                // Write output
                const z_local = LocalTensor(VECOUT, z, tile_len, offset);
                Add(z_local, data, 0.0, tile_len);
            }
        }
    }
}
'''
