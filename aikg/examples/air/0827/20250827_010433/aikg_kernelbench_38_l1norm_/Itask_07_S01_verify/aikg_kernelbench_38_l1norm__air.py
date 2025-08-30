import numpy as np


air_code='''
def aikg_kernelbench_38_l1norm_(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 16;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const dim: i32 = 16384;
        const tile_size: i32 = 128;
        const num_tiles: i32 = dim / tile_size;
        const sample_offset: i32 = blockIdx * dim;
        
        const accumulator = LocalTensor(VECCALC, f32, tile_size);
        Duplicate(accumulator, 0.0, tile_size);
        
        for tile_idx in num_tiles {
            const offset: i32 = sample_offset + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            const abs_tile = LocalTensor(VECCALC, f32, tile_size);
            Abs(abs_tile, x_tile, tile_size);
            Add(accumulator, accumulator, abs_tile, tile_size);
        }
        
        const sum_result = LocalTensor(VECCALC, f32, 8);
        const workspace = LocalTensor(VECCALC, f32, 8);
        ReduceSum(sum_result, accumulator, workspace, tile_size);
        const sum_abs: f32 = sum_result[0];
        
        for tile_idx in num_tiles {
            const offset: i32 = sample_offset + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            const z_tile = LocalTensor(VECOUT, z, tile_size, offset);
            Div(z_tile, x_tile, sum_abs, tile_size);
        }
    }
}
'''
