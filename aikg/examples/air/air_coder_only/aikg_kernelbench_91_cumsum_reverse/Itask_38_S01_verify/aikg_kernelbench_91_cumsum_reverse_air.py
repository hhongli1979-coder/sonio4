import numpy as np


KERNEL='''
def aikg_kernelbench_91_cumsum_reverse_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 128;
    const dim1: i32 = 4096;
    const tile_len: i32 = 128;
    const num_tiles: i32 = dim1 / tile_len;
    const used_cores: i32 = 16;
    const batch_per_core: i32 = batch_size / used_cores;
    
    const block_idx = GetBlockIdx();
    if block_idx < used_cores {
        const start_batch = block_idx * batch_per_core;
        
        const x_local = LocalTensor(VECCALC, f32, tile_len);
        const tmp_local = LocalTensor(VECCALC, f32, tile_len);
        const scalar_vec = LocalTensor(VECCALC, f32, tile_len);
        
        for local_batch in 0..batch_per_core by 1 {
            const batch_index = start_batch + local_batch;
            mut acc: f32 = 0.0;
            
            for k in 0..num_tiles by 1 {
                const tile_index = num_tiles - 1 - k;
                const offset = batch_index * dim1 + tile_index * tile_len;
                
                const x_tile = LocalTensor(VECIN, x, tile_len, offset, tile_len, 1);
                Duplicate(scalar_vec, 0.0, tile_len);
                Add(x_local, x_tile, scalar_vec, tile_len);
                
                mut tile_acc: f32 = 0.0;
                for j in 0..tile_len by 1 {
                    const idx_in_tile = tile_len - 1 - j;
                    tile_acc = tile_acc + x_local[idx_in_tile];
                    tmp_local[idx_in_tile] = tile_acc;
                }
                
                const tile_sum: f32 = tmp_local[0];
                Duplicate(scalar_vec, acc, tile_len);
                Add(tmp_local, tmp_local, scalar_vec, tile_len);
                acc = acc + tile_sum;
                
                const z_tile = LocalTensor(VECOUT, z, tile_len, offset, tile_len, 1);
                Duplicate(scalar_vec, 0.0, tile_len);
                Add(z_tile, tmp_local, scalar_vec, tile_len);
            }
        }
    }
}
'''
