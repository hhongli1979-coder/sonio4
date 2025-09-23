import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_19_relu_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim: i32,
    z: GlobalTensor[f16],
):
    BLOCK_LENGTH: i32 = dim
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    blockIdx = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        zero_tbuf = TBuf(f16, TILE_LENGTH)
        
        zero_vec = Get(zero_tbuf)
        Duplicate(zero_vec, 0.0, TILE_LENGTH)  # 预填充零向量，避免循环内重复计算

        for i in range(BLOCK_LENGTH // TILE_LENGTH):
            offset: i32 = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH
            
            x_local = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)
            
            Max(z_alloc, x_local, zero_vec, TILE_LENGTH)  # 直接计算 ReLU: max(x, 0)
            
            FreeTensor(in_que, x_local)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)

KERNEL = aikg_kernelbench_19_relu_custom