import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_26_gelu_custom(
    x: GlobalTensor[f16],
    batch_size: i32,
    dim_size: i32,
    z: GlobalTensor[f16],
):
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    blockIdx: i32 = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        in_que = Queue(VECIN, f16, 1, TILE_LENGTH)
        out_que = Queue(VECOUT, f16, 1, TILE_LENGTH)
        scalar_tbuf = TBuf(f16, TILE_LENGTH)
        bufA_tbuf = TBuf(f16, TILE_LENGTH)
        bufB_tbuf = TBuf(f16, TILE_LENGTH)
        
        scalar = Get(scalar_tbuf)
        bufA = Get(bufA_tbuf)
        bufB = Get(bufB_tbuf)

        for i in range(dim_size // TILE_LENGTH):
            offset: i32 = blockIdx * dim_size + i * TILE_LENGTH
            
            x_tile = load_input(in_que, x, offset, TILE_LENGTH, f16)
            z_alloc = AllocTensor(out_que)
            
            # Compute x^2 -> bufA
            Mul(bufA, x_tile, x_tile, TILE_LENGTH)
            # Compute x^3 -> bufB
            Mul(bufB, bufA, x_tile, TILE_LENGTH)
            # Compute 0.044715 * x^3 -> bufA
            Duplicate(scalar, 0.044715, TILE_LENGTH)
            Mul(bufA, bufB, scalar, TILE_LENGTH)
            # Compute inner = x + 0.044715*x^3 -> bufB
            Add(bufB, x_tile, bufA, TILE_LENGTH)
            # Compute sqrt(2/pi) * inner -> bufA
            Duplicate(scalar, 0.7978845608, TILE_LENGTH)  # sqrt(2/pi) approximation
            Mul(bufA, bufB, scalar, TILE_LENGTH)
            # Compute tanh term -> bufB
            Tanh(bufB, bufA, TILE_LENGTH)
            # Compute 1 + tanh -> bufA
            Duplicate(scalar, 1.0, TILE_LENGTH)
            Add(bufA, scalar, bufB, TILE_LENGTH)
            # Compute x * (1+tanh) -> bufB
            Mul(bufB, x_tile, bufA, TILE_LENGTH)
            # Compute 0.5 * x * (1+tanh) -> z_alloc
            Duplicate(scalar, 0.5, TILE_LENGTH)
            Mul(z_alloc, bufB, scalar, TILE_LENGTH)
            
            FreeTensor(in_que, x_tile)
            store_output(out_que, z, offset, z_alloc, TILE_LENGTH, f16)


KERNEL = aikg_kernelbench_26_gelu_custom