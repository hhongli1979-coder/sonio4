import numpy as np

from pyair.api import *

@air_kernel
def elu_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    blockIdx = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        mask_tbuf = TBuf(u8, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        exp_x_tbuf = TBuf(f16, TILE_LENGTH)
        exp_minus_one_tbuf = TBuf(f16, TILE_LENGTH)
        
        mask = Get(mask_tbuf)
        scalar = Get(scalar_tbuf)
        exp_x = Get(exp_x_tbuf)
        exp_minus_one = Get(exp_minus_one_tbuf)
        
        num_tiles: i32 = dim_size // TILE_LENGTH
        for i in range(num_tiles):
            offset: i32 = blockIdx * dim_size + i * TILE_LENGTH
            x_tile = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_tile = AllocTensor(out_que)
            
            Duplicate(scalar, 0.0, TILE_LENGTH)
            Compare(mask, x_tile, scalar, "Enum::GE", TILE_LENGTH)
            
            Exp(exp_x, x_tile, TILE_LENGTH)
            
            Duplicate(scalar, 1.0, TILE_LENGTH)
            Sub(exp_minus_one, exp_x, scalar, TILE_LENGTH)
            
            Select(z_tile, mask, x_tile, exp_minus_one, "Enum::SEL_MODE_0", TILE_LENGTH)
            
            FreeTensor(in_que, x_tile)
            store_output(out_que, z, offset, z_tile, TILE_LENGTH, f16)

KERNEL = elu_custom