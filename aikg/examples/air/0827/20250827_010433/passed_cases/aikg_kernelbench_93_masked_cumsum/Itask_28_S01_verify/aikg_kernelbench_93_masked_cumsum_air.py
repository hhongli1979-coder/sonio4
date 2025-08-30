import numpy as np


air_code='''
def aikg_kernelbench_93_masked_cumsum(x: GlobalTensor<f32>, mask: GlobalTensor<i16>, z: GlobalTensor<f32>) {
    const inner_val: i32 = 2048;
    const tile_len: i32 = 128;
    const num_tiles: i32 = 16; // 2048 / 128 = 16
    const batch_size: i32 = 128;
    const USED_CORES: i32 = 16;
    const rows_per_core: i32 = 8; // 128 / 16 = 8
    const blockIdx = GetBlockIdx();
    const zero_i16: i16 = 0;
    const zero_f32: f32 = 0.0;
    
    if blockIdx < USED_CORES {
        const start_row = blockIdx * rows_per_core;
        for local_row in rows_per_core {
            const row_idx = start_row + local_row;
            mut running_sum: f32 = 0.0;
            for j in num_tiles {
                const offset = row_idx * inner_val + j * tile_len;
                // Load input tiles
                const x_local = LocalTensor(VECIN, x, tile_len, offset);
                const mask_local = LocalTensor(VECIN, mask, tile_len, offset);
                // Copy to VECCALC for processing
                const x_tmp = LocalTensor(VECCALC, f32, tile_len);
                Add(x_tmp, x_local, zero_f32, tile_len);
                const mask_tmp = LocalTensor(VECCALC, i16, tile_len);
                Add(mask_tmp, mask_local, zero_i16, tile_len);
                // Cast mask to f32
                const mask_f32 = LocalTensor(VECCALC, f32, tile_len);
                Cast(mask_f32, mask_tmp, "RoundMode::CAST_NONE", tile_len);
                // Apply mask: x * mask
                const masked_x = LocalTensor(VECCALC, f32, tile_len);
                Mul(masked_x, x_tmp, mask_f32, tile_len);
                // Perform cumulative sum on the tile
                const cumsum_local = LocalTensor(VECCALC, f32, tile_len);
                const lastRow_local = LocalTensor(VECCALC, f32, tile_len);
                CumSum(cumsum_local, lastRow_local, masked_x, (1, tile_len));
                // Add the running sum from previous tiles
                const z_tmp = LocalTensor(VECCALC, f32, tile_len);
                Add(z_tmp, cumsum_local, running_sum, tile_len);
                // Write output
                const z_local = LocalTensor(VECOUT, z, tile_len, offset);
                Add(z_local, z_tmp, zero_f32, tile_len);
                // Update running sum with the last element of the current tile's cumsum
                running_sum = running_sum + cumsum_local[tile_len - 1];
            }
        }
    }
}
'''
