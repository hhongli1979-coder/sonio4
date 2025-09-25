import numpy as np


KERNEL='''
def product_reduction_over_a_dimension_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const dim1: i32 = 256;
    const dim2: i32 = 256;
    const TILE: i32 = 128;

    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = batch_size;

    if block_idx < used_cores {
        const batch_offset: i32 = block_idx * dim2;
        const num_tiles: i32 = (dim2 + TILE - 1) / TILE;
        for tile_idx in 0..num_tiles {
            const start_j: i32 = tile_idx * TILE;
            mut tile_len: i32 = TILE;
            if start_j + TILE > dim2 {
                tile_len = dim2 - start_j;
            }
            const z_tile = LocalTensor(VECOUT, z, tile_len, batch_offset + start_j, TILE, 1);
            Duplicate(z_tile, 1.0, tile_len);
            for i in 0..dim1 {
                const x_offset: i32 = block_idx * dim1 * dim2 + i * dim2 + start_j;
                const x_tile = LocalTensor(VECIN, x, tile_len, x_offset, TILE, 1);
                Mul(z_tile, z_tile, x_tile, tile_len);
            }
        }
    }
}
'''
