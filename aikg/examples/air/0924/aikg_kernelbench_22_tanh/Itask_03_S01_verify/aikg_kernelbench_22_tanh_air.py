import numpy as np

from pyair.api import *

@air_kernel
def tanh_custom(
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
        
        num_tiles: i32 = dim_size // TILE_LENGTH
        
        for i in range(num_tiles):
            offset: i32 = blockIdx * dim_size + i * TILE_LENGTH
            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)
            Tanh(z_alloc, x_local, TILE_LENGTH)
            FreeTensor(in_que, x_local)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)

KERNEL = tanh_custom