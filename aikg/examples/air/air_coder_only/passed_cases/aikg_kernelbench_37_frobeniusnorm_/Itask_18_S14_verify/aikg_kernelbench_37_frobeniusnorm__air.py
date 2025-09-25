import numpy as np


KERNEL='''
def aikg_kernelbench_37_frobeniusnorm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const F: i32 = 64;
    const H: i32 = 16;
    const W: i32 = 16;
    const total_elements: i32 = B * F * H * W;
    const TILE_LEN: i32 = 128;
    const num_tiles: i32 = total_elements / TILE_LEN;
    
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = 1;
    
    if blockIdx < USED_CORES {
        mut sum_sq: f32 = 0.0;
        
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = tile_idx * TILE_LEN;
            const x_tile = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
            const sq_tile = LocalTensor(VECCALC, f32, TILE_LEN);
            Mul(sq_tile, x_tile, x_tile, TILE_LEN);
            
            const work_tensor = LocalTensor(VECCALC, f32, 8);
            const reduce_dst = LocalTensor(VECCALC, f32, 1);
            ReduceSum(reduce_dst, sq_tile, work_tensor, TILE_LEN);
            
            sum_sq = sum_sq + reduce_dst[0];
        }
        
        const norm: f32 = sqrt(sum_sq);
        
        for tile_idx in 0..num_tiles by 1 {
            const offset: i32 = tile_idx * TILE_LEN;
            const x_tile = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
            const z_tile = LocalTensor(VECOUT, z, TILE_LEN, offset, TILE_LEN, 1);
            const norm_vec = LocalTensor(VECCALC, f32, TILE_LEN);
            Duplicate(norm_vec, norm, TILE_LEN);
            Div(z_tile, x_tile, norm_vec, TILE_LEN);
        }
    }
}
'''
