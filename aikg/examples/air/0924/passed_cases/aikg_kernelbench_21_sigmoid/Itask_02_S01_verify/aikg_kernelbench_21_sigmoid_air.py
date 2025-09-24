import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_21_sigmoid_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    block_idx = GetBlockIdx()
    USED_CORES: i32 = batch_size
    
    if block_idx < USED_CORES:
        pipe = Pipe()
        in_queue = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_queue = Queue(VECOUT, f16, 1, TILE_LENGTH)
        num_tiles: i32 = dim // TILE_LENGTH
        
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        neg_x_tbuf = TBuf(f16, TILE_LENGTH)
        exp_neg_x_tbuf = TBuf(f16, TILE_LENGTH)
        denom_tbuf = TBuf(f16, TILE_LENGTH)
        
        scalar_vec = Get(scalar_tbuf)
        neg_x = Get(neg_x_tbuf)
        exp_neg_x = Get(exp_neg_x_tbuf)
        denom = Get(denom_tbuf)
        
        for tile_idx in range(num_tiles):
            offset: i32 = block_idx * dim + tile_idx * TILE_LENGTH
            x_tile = load_input(in_queue, x, offset, TILE_LENGTH, f16)
            z_tile = AllocTensor(out_queue)
            
            Duplicate(scalar_vec, 0.0, TILE_LENGTH)
            Sub(neg_x, scalar_vec, x_tile, TILE_LENGTH)
            
            Exp(exp_neg_x, neg_x, TILE_LENGTH)
            
            Duplicate(scalar_vec, 1.0, TILE_LENGTH)
            Add(denom, scalar_vec, exp_neg_x, TILE_LENGTH)
            
            Reciprocal(z_tile, denom, TILE_LENGTH)
            
            FreeTensor(in_queue, x_tile)
            store_output(out_queue, z, offset, z_tile, TILE_LENGTH, f16)

KERNEL = aikg_kernelbench_21_sigmoid_custom