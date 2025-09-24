import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_32_hardtanh_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    block_idx = GetBlockIdx()
    USED_CORES: i32 = batch_size
    
    if block_idx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        num_tiles: i32 = dim_size // TILE_LENGTH
        
        # Declare TBuf for intermediate results and constants
        tmp_tbuf = TBuf(f16, TILE_LENGTH)
        minus_one_tbuf = TBuf(f16, TILE_LENGTH)
        one_tbuf = TBuf(f16, TILE_LENGTH)
        
        # Get local tensor references
        tmp = Get(tmp_tbuf)
        minus_one = Get(minus_one_tbuf)
        one = Get(one_tbuf)
        
        # Pre-set constant values
        Duplicate(minus_one, -1.0, TILE_LENGTH)
        Duplicate(one, 1.0, TILE_LENGTH)
        
        for i in range(num_tiles):
            offset: i32 = block_idx * dim_size + i * TILE_LENGTH
            x_tile = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_tile = AllocTensor(out_que)
            
            # HardTanh: min(max(x, -1.0), 1.0)
            Max(tmp, x_tile, minus_one, TILE_LENGTH)  # tmp = max(x_tile, -1.0)
            Min(z_tile, tmp, one, TILE_LENGTH)        # z_tile = min(tmp, 1.0)
            
            FreeTensor(in_que, x_tile)
            store_output(out_que, z, offset, z_tile, TILE_LENGTH, f16)


KERNEL = aikg_kernelbench_32_hardtanh_custom