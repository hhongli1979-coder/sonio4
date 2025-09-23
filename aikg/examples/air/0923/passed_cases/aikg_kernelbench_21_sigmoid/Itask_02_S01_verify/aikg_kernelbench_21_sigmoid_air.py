import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_21_sigmoid_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = batch_size
    
    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f16, 1, TILE_LENGTH)
        z_queue = Queue(VECOUT, f16, 1, TILE_LENGTH)
        num_tiles: i32 = dim_size // TILE_LENGTH
        
        scalar_buf = TBuf(f16, TILE_LENGTH)
        tmp1_buf = TBuf(f16, TILE_LENGTH)
        tmp2_buf = TBuf(f16, TILE_LENGTH)
        
        scalar_tensor = Get(scalar_buf)
        tmp1 = Get(tmp1_buf)
        tmp2 = Get(tmp2_buf)
        
        c_zero: f16 = f16(0.0)
        c_one: f16 = f16(1.0)
        
        for tile_idx in range(num_tiles):
            offset: i32 = block_idx * dim_size + tile_idx * TILE_LENGTH
            x_tile = load_input(x_queue, x, offset, TILE_LENGTH, f16)
            z_tile = AllocTensor(z_queue)
            
            Duplicate(scalar_tensor, c_zero, TILE_LENGTH)
            Sub(tmp1, scalar_tensor, x_tile, TILE_LENGTH)
            
            Exp(tmp2, tmp1, TILE_LENGTH)
            
            Duplicate(scalar_tensor, c_one, TILE_LENGTH)
            Add(tmp1, scalar_tensor, tmp2, TILE_LENGTH)
            
            Reciprocal(z_tile, tmp1, TILE_LENGTH)
            
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, TILE_LENGTH, f16)

KERNEL = aikg_kernelbench_21_sigmoid_custom