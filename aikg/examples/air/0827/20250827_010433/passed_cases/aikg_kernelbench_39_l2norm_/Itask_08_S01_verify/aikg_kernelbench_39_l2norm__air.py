import numpy as np


air_code='''
def aikg_kernelbench_39_l2norm_(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 16;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const dim: i32 = 16384;
        const tile_size: i32 = 128;
        const num_tiles: i32 = dim / tile_size;  // 128
        const base_offset: i32 = blockIdx * dim;
        
        // Initialize accumulator for squared values
        const accumulator = LocalTensor(VECCALC, f32, tile_size);
        Duplicate(accumulator, 0.0, tile_size);
        
        // Compute sum of squares
        for tile_idx in num_tiles {
            const offset = base_offset + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            const sq_tile = LocalTensor(VECCALC, f32, tile_size);
            Mul(sq_tile, x_tile, x_tile, tile_size);
            Add(accumulator, accumulator, sq_tile, tile_size);
        }
        
        // Reduce to scalar sum
        const sum_result = LocalTensor(VECCALC, f32, 8);
        const workspace = LocalTensor(VECCALC, f32, 8);
        ReduceSum(sum_result, accumulator, workspace, tile_size);
        const total_sum: f32 = sum_result[0];
        
        // Compute L2 norm
        const norm: f32 = sqrt(total_sum);
        
        // Normalize each element
        for tile_idx in num_tiles {
            const offset = base_offset + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            const z_tile = LocalTensor(VECOUT, z, tile_size, offset);
            Div(z_tile, x_tile, norm, tile_size);
        }
    }
}
'''
