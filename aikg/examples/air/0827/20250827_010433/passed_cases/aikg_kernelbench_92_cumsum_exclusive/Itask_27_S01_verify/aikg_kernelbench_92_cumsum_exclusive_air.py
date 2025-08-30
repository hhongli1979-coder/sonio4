import numpy as np


air_code='''
def aikg_kernelbench_92_cumsum_exclusive(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const inner_val: i32 = 4096;
    const tile_len: i32 = 128;
    const num_tiles: i32 = 32; // inner_val / tile_len
    const batch_size: i32 = 128;
    const USED_CORES: i32 = 16;
    const rows_per_core: i32 = 8; // batch_size / USED_CORES
    
    const blockIdx = GetBlockIdx();
    
    if blockIdx < USED_CORES {
        const start_row = blockIdx * rows_per_core;
        for local_row in rows_per_core {
            const row_idx = start_row + local_row;
            mut running_sum: f32 = 0.0;
            
            for j in num_tiles {
                const offset = row_idx * inner_val + j * tile_len;
                // Load input tile
                const x_in = LocalTensor(VECIN, x, tile_len, offset);
                const x_local = LocalTensor(VECCALC, f32, tile_len);
                Add(x_local, x_in, 0.0, tile_len); // Copy to VECCALC for element access
                
                // Compute inclusive cumsum for the tile
                const cumsum_local = LocalTensor(VECCALC, f32, tile_len);
                const lastRow_local = LocalTensor(VECCALC, f32, tile_len); // Required for CumSum
                CumSum(cumsum_local, lastRow_local, x_local, (1, tile_len));
                
                // Add running sum to get global inclusive cumsum
                const global_inc = LocalTensor(VECCALC, f32, tile_len);
                Add(global_inc, cumsum_local, running_sum, tile_len);
                
                // Compute exclusive cumsum: global_inclusive - x
                const exclusive = LocalTensor(VECCALC, f32, tile_len);
                Sub(exclusive, global_inc, x_local, tile_len);
                
                // Write output
                const z_out = LocalTensor(VECOUT, z, tile_len, offset);
                Add(z_out, exclusive, 0.0, tile_len);
                
                // Update running_sum with last element of global inclusive cumsum
                running_sum = global_inc[tile_len - 1];
            }
        }
    }
}
'''
