import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_34_instancenorm_custom(
    x: GlobalTensor[f32],
    batch: i32,
    features: i32,
    dim1: i32,
    dim2: i32,
    z: GlobalTensor[f32],
):
    TILE_SIZE: i32 = 128
    eps: f32 = 1e-5
    
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = batch
    
    if blockIdx < USED_CORES:
        pipe = Pipe()
        N: i32 = dim1 * dim2
        num_tiles: i32 = N // TILE_SIZE
        
        x_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        z_queue = Queue(VECOUT, f32, 1, TILE_SIZE)
        
        work_tbuf = TBuf(f32, TILE_SIZE)
        sum_dst_tbuf = TBuf(f32, 16)
        temp_tbuf = TBuf(f32, TILE_SIZE)
        scalar_vec_tbuf = TBuf(f32, TILE_SIZE)
        
        work = Get(work_tbuf)
        sum_dst = Get(sum_dst_tbuf)
        temp = Get(temp_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        
        batch_idx: i32 = blockIdx
        
        for feature_idx in range(features):
            sum_x: f32 = 0.0
            sum_x2: f32 = 0.0
            
            for t in range(num_tiles):
                offset: i32 = batch_idx * (features * dim1 * dim2) + feature_idx * (dim1 * dim2) + t * TILE_SIZE
                x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
                
                ReduceSum(sum_dst, x_tile, work, TILE_SIZE)
                sum_block_x: f32 = sum_dst[[0]]
                
                Mul(temp, x_tile, x_tile, TILE_SIZE)
                ReduceSum(sum_dst, temp, work, TILE_SIZE)
                sum_block_x2: f32 = sum_dst[[0]]
                
                sum_x = sum_x + sum_block_x
                sum_x2 = sum_x2 + sum_block_x2
                
                FreeTensor(x_queue, x_tile)
            
            N_val: f32 = f32(N)
            mean: f32 = sum_x / N_val
            mean_sq: f32 = mean * mean
            var: f32 = (sum_x2 / N_val) - mean_sq
            std: f32 = sqrt(var + eps)
            
            for t in range(num_tiles):
                offset: i32 = batch_idx * (features * dim1 * dim2) + feature_idx * (dim1 * dim2) + t * TILE_SIZE
                x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
                z_tile = AllocTensor(z_queue)
                
                Duplicate(scalar_vec, mean, TILE_SIZE)
                Sub(z_tile, x_tile, scalar_vec, TILE_SIZE)
                
                Duplicate(scalar_vec, std, TILE_SIZE)
                Div(z_tile, z_tile, scalar_vec, TILE_SIZE)
                
                FreeTensor(x_queue, x_tile)
                store_output(z_queue, z, offset, z_tile, TILE_SIZE, f32)

KERNEL = aikg_kernelbench_34_instancenorm_custom