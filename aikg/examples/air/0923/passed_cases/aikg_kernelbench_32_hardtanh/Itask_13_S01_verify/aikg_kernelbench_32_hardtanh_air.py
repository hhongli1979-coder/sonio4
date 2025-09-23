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
    blockIdx = GetBlockIdx()
    
    if blockIdx < batch_size:
        pipe = Pipe()
        in_queue = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_queue = Queue(VECOUT, f16, 1, TILE_LENGTH)
        num_tiles = dim_size // TILE_LENGTH
        
        mask_low_tbuf = TBuf(u8, TILE_LENGTH)
        mask_high_tbuf = TBuf(u8, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        temp_tbuf = TBuf(f16, TILE_LENGTH)
        
        mask_low = Get(mask_low_tbuf)
        mask_high = Get(mask_high_tbuf)
        scalar_vec = Get(scalar_tbuf)
        temp = Get(temp_tbuf)
        
        for tile_idx in range(num_tiles):
            offset = blockIdx * dim_size + tile_idx * TILE_LENGTH
            x_tile = load_input(in_queue, x, offset, TILE_LENGTH, f16)
            z_tile = AllocTensor(out_queue)
            
            Duplicate(scalar_vec, -1.0, TILE_LENGTH)
            Compare(mask_low, x_tile, scalar_vec, "Enum::LT", TILE_LENGTH)
            Select(temp, mask_low, scalar_vec, x_tile, "Enum::SEL_MODE_0", TILE_LENGTH)
            
            Duplicate(scalar_vec, 1.0, TILE_LENGTH)
            Compare(mask_high, temp, scalar_vec, "Enum::GT", TILE_LENGTH)
            Select(z_tile, mask_high, scalar_vec, temp, "Enum::SEL_MODE_0", TILE_LENGTH)
            
            FreeTensor(in_queue, x_tile)
            store_output(out_queue, z, offset, z_tile, TILE_LENGTH, f16)

KERNEL = aikg_kernelbench_32_hardtanh_custom