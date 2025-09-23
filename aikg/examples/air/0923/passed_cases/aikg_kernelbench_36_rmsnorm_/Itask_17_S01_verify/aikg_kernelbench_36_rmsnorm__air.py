import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_36_rmsnorm_custom(
    x: GlobalTensor[f32], batch: i32, features: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]
):
    hw: i32 = dim1 * dim2
    chw: i32 = features * hw
    TILE: i32 = 128
    num_blocks: i32 = (hw + TILE - 1) // TILE
    
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = batch
    
    if blockIdx < USED_CORES:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, TILE)
        z_queue = Queue(VECOUT, f32, 1, TILE)
        
        sum_sq_tbuf = TBuf(f32, TILE)
        sq_tbuf = TBuf(f32, TILE)
        rms_tbuf = TBuf(f32, TILE)
        scalar_vec_tbuf = TBuf(f32, TILE)
        
        sum_sq = Get(sum_sq_tbuf)
        sq = Get(sq_tbuf)
        rms = Get(rms_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        
        batch_idx = blockIdx
        base = batch_idx * chw
        
        for block_i in range(num_blocks):
            offset_block: i32 = block_i * TILE
            current_tile_size: i32 = TILE
            if block_i == num_blocks - 1:
                current_tile_size = hw - offset_block
            
            Duplicate(scalar_vec, 0.0, current_tile_size)
            DataCopy(sum_sq, scalar_vec, current_tile_size)
            
            for c in range(features):
                offset: i32 = base + c * hw + offset_block
                x_tile = load_input(x_queue, x, offset, current_tile_size, f32)
                Mul(sq, x_tile, x_tile, current_tile_size)
                Add(sum_sq, sum_sq, sq, current_tile_size)
                FreeTensor(x_queue, x_tile)
            
            Duplicate(scalar_vec, f32(features), current_tile_size)
            Div(rms, sum_sq, scalar_vec, current_tile_size)
            
            Duplicate(scalar_vec, 1e-5, current_tile_size)
            Add(rms, rms, scalar_vec, current_tile_size)
            
            Sqrt(rms, rms, current_tile_size)
            
            for c in range(features):
                offset: i32 = base + c * hw + offset_block
                x_tile = load_input(x_queue, x, offset, current_tile_size, f32)
                z_tile = AllocTensor(z_queue)
                Div(z_tile, x_tile, rms, current_tile_size)
                FreeTensor(x_queue, x_tile)
                store_output(z_queue, z, offset, z_tile, current_tile_size, f32)


KERNEL = aikg_kernelbench_36_rmsnorm_custom