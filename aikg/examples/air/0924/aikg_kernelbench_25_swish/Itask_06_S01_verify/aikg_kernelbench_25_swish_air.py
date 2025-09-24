import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_25_swish_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    block_idx = GetBlockIdx()
    if block_idx < batch_size:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        neg_x_tbuf = TBuf(f16, TILE_LENGTH)
        exp_neg_x_tbuf = TBuf(f16, TILE_LENGTH)
        one_plus_tbuf = TBuf(f16, TILE_LENGTH)
        
        scalar_vec = Get(scalar_tbuf)
        neg_x = Get(neg_x_tbuf)
        exp_neg_x = Get(exp_neg_x_tbuf)
        one_plus = Get(one_plus_tbuf)
        
        num_tiles: i32 = dim_size // TILE_LENGTH
        for tile_idx in range(num_tiles):
            offset: i32 = block_idx * dim_size + tile_idx * TILE_LENGTH
            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)
            
            Duplicate(scalar_vec, -1.0, TILE_LENGTH)
            Mul(neg_x, x_local, scalar_vec, TILE_LENGTH)
            
            Exp(exp_neg_x, neg_x, TILE_LENGTH)
            
            Duplicate(scalar_vec, 1.0, TILE_LENGTH)
            Add(one_plus, scalar_vec, exp_neg_x, TILE_LENGTH)
            
            Reciprocal(one_plus, one_plus, TILE_LENGTH)
            
            Mul(z_alloc, x_local, one_plus, TILE_LENGTH)
            
            FreeTensor(in_que, x_local)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)


KERNEL = aikg_kernelbench_25_swish_custom