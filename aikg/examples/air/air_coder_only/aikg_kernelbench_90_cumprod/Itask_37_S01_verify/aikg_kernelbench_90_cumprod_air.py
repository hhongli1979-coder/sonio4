import numpy as np


KERNEL='''
def aikg_kernelbench_90_cumprod_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 128;
    const dim1: i32 = 4096;
    const TILE_SIZE: i32 = 128;
    const num_tiles: i32 = dim1 / TILE_SIZE;
    const block_idx = GetBlockIdx();
    const used_cores: i32 = 16;
    if block_idx < used_cores {
        const start_batch: i32 = block_idx * 8;
        for local_batch in 0..8 {
            const batch_idx: i32 = start_batch + local_batch;
            const cum_tensor = LocalTensor(VECCALC, f32, 1);
            cum_tensor[0] = 1.0;
            for tile_idx in 0..num_tiles {
                const offset: i32 = batch_idx * dim1 + tile_idx * TILE_SIZE;
                const x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1);
                const z_tile = LocalTensor(VECOUT, z, TILE_SIZE, offset, TILE_SIZE, 1);
                mut current_cum: f32 = cum_tensor[0];
                for j in 0..TILE_SIZE {
                    const x_val: f32 = x_tile[j];
                    const y_val: f32 = current_cum * x_val;
                    z_tile[j] = y_val;
                    current_cum = y_val;
                }
                cum_tensor[0] = current_cum;
            }
        }
    }
}
'''
