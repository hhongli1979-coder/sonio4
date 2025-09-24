import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_88_mingptnewgelu_custom(x: GlobalTensor[f32], batch_size: i32, dim: i32, z: GlobalTensor[f32]):
    USED_CORES: i32 = batch_size
    blockIdx: i32 = GetBlockIdx()
    
    if blockIdx < USED_CORES:
        pipe = Pipe()
        TILE_LENGTH: i32 = 128
        num_tiles: i32 = dim // TILE_LENGTH
        
        x_queue = Queue(VECIN, f32, 1, TILE_LENGTH)
        z_queue = Queue(VECOUT, f32, 1, TILE_LENGTH)
        
        sq_tbuf = TBuf(f32, TILE_LENGTH)
        cubic_tbuf = TBuf(f32, TILE_LENGTH)
        sum_tbuf = TBuf(f32, TILE_LENGTH)
        inner_tbuf = TBuf(f32, TILE_LENGTH)
        tanh_tbuf = TBuf(f32, TILE_LENGTH)
        one_plus_tbuf = TBuf(f32, TILE_LENGTH)
        factor_tbuf = TBuf(f32, TILE_LENGTH)
        cubic_coeff_tbuf = TBuf(f32, TILE_LENGTH)
        half_tbuf = TBuf(f32, TILE_LENGTH)
        one_tbuf = TBuf(f32, TILE_LENGTH)
        
        sq = Get(sq_tbuf)
        cubic = Get(cubic_tbuf)
        sum_val = Get(sum_tbuf)
        inner = Get(inner_tbuf)
        tanh_val = Get(tanh_tbuf)
        one_plus = Get(one_plus_tbuf)
        factor_vec = Get(factor_tbuf)
        cubic_coeff_vec = Get(cubic_coeff_tbuf)
        half_vec = Get(half_tbuf)
        one_vec = Get(one_tbuf)
        
        FACTOR: f32 = 0.7978845608028654
        CUBIC_COEFF: f32 = 0.044715
        HALF: f32 = 0.5
        ONE: f32 = 1.0
        
        Duplicate(factor_vec, FACTOR, TILE_LENGTH)
        Duplicate(cubic_coeff_vec, CUBIC_COEFF, TILE_LENGTH)
        Duplicate(half_vec, HALF, TILE_LENGTH)
        Duplicate(one_vec, ONE, TILE_LENGTH)
        
        batch_idx: i32 = blockIdx
        base_offset: i32 = batch_idx * dim
        
        for i in range(num_tiles):
            tile_offset: i32 = i * TILE_LENGTH
            global_offset: i32 = base_offset + tile_offset
            
            x_tile = load_input(x_queue, x, global_offset, TILE_LENGTH, f32)
            z_tile = AllocTensor(z_queue)
            
            Mul(sq, x_tile, x_tile, TILE_LENGTH)
            Mul(cubic, x_tile, sq, TILE_LENGTH)
            Mul(cubic, cubic, cubic_coeff_vec, TILE_LENGTH)
            Add(sum_val, x_tile, cubic, TILE_LENGTH)
            Mul(inner, factor_vec, sum_val, TILE_LENGTH)
            Tanh(tanh_val, inner, TILE_LENGTH)
            Add(one_plus, one_vec, tanh_val, TILE_LENGTH)
            Mul(one_plus, half_vec, one_plus, TILE_LENGTH)
            Mul(z_tile, x_tile, one_plus, TILE_LENGTH)
            
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, global_offset, z_tile, TILE_LENGTH, f32)


KERNEL = aikg_kernelbench_88_mingptnewgelu_custom