import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_20_leakyrelu_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    blockIdx = GetBlockIdx()
    
    if blockIdx < batch_size:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        mask_tbuf = TBuf(u8, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        temp_tbuf = TBuf(f16, TILE_LENGTH)
        
        mask = Get(mask_tbuf)
        scalar = Get(scalar_tbuf)
        temp = Get(temp_tbuf)
        
        num_tiles: i32 = dim // TILE_LENGTH
        for i in range(num_tiles):
            offset: i32 = blockIdx * dim + i * TILE_LENGTH
            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)
            
            Duplicate(scalar, 0.0, TILE_LENGTH)
            Compare(mask, x_local, scalar, "Enum::GT", TILE_LENGTH)
            
            Duplicate(scalar, 0.01, TILE_LENGTH)
            Mul(temp, x_local, scalar, TILE_LENGTH)
            
            Select(z_alloc, mask, x_local, temp, "Enum::SEL_MODE_0", TILE_LENGTH)
            FreeTensor(in_que, x_local)
            
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)


KERNEL = aikg_kernelbench_20_leakyrelu_custom