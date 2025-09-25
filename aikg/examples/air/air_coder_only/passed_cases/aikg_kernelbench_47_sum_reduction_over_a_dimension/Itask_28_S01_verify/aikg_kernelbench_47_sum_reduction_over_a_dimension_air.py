import numpy as np


KERNEL='''
def sum_reduction_over_a_dimension_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const dim1: i32 = 256;
    const dim2: i32 = 256;
    const TILE: i32 = 128;
    
    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = batch_size;
    
    if block_idx < used_cores {
        for c_block in 0..dim2 by TILE {
            const tile_len: i32 = TILE;
            const output_offset: i32 = block_idx * dim2 + c_block;
            const z_tile = LocalTensor(VECOUT, z, tile_len, output_offset, tile_len, 1);
            Duplicate(z_tile, 0.0, tile_len);
            
            for i in 0..dim1 {
                const input_offset: i32 = block_idx * dim1 * dim2 + i * dim2 + c_block;
                const x_tile = LocalTensor(VECIN, x, tile_len, input_offset, tile_len, 1);
                Add(z_tile, z_tile, x_tile, tile_len);
            }
        }
    }
}
'''
