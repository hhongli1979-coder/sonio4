import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_19_relu_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    blockIdx = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        scalar_tensor = Get(scalar_tbuf)

        num_tiles: i32 = dim // TILE_LENGTH
        for i in range(num_tiles):
            offset: i32 = blockIdx * dim + i * TILE_LENGTH
            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)
            Duplicate(scalar_tensor, f16(0.0), TILE_LENGTH)
            Max(z_alloc, x_local, scalar_tensor, TILE_LENGTH)
            FreeTensor(in_que, x_local)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)

KERNEL = aikg_kernelbench_19_relu_custom