import numpy as np

from pyair.api import *

@air_kernel
def mingptnewgelu_custom(x: GlobalTensor[f32], batch_size: i32, dim: i32, z: GlobalTensor[f32]):
    factor_val: f32 = 0.7978845608028654
    cubic_factor_val: f32 = 0.044715
    half_val: f32 = 0.5
    one_val: f32 = 1.0
    TILE_LENGTH: i32 = 128
    USED_CORES: i32 = batch_size
    blockIdx: i32 = GetBlockIdx()

    if blockIdx < USED_CORES:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, TILE_LENGTH)
        z_queue = Queue(VECOUT, f32, 1, TILE_LENGTH)
        
        const_tbuf = TBuf(f32, TILE_LENGTH)
        temp1_tbuf = TBuf(f32, TILE_LENGTH)
        temp2_tbuf = TBuf(f32, TILE_LENGTH)
        
        const_vec = Get(const_tbuf)
        temp1 = Get(temp1_tbuf)
        temp2 = Get(temp2_tbuf)
        
        batch_idx: i32 = blockIdx
        base_offset: i32 = batch_idx * dim
        num_tiles: i32 = dim // TILE_LENGTH
        
        for i in range(num_tiles):
            offset: i32 = base_offset + i * TILE_LENGTH
            x_tile = load_input(x_queue, x, offset, TILE_LENGTH, f32)
            
            # Compute x^2
            Mul(temp1, x_tile, x_tile, TILE_LENGTH)
            
            # Compute x^3
            Mul(temp2, temp1, x_tile, TILE_LENGTH)
            
            # Compute cubic = 0.044715 * x^3
            Duplicate(const_vec, cubic_factor_val, TILE_LENGTH)
            Mul(temp1, temp2, const_vec, TILE_LENGTH)
            
            # Compute x + cubic
            Add(temp2, x_tile, temp1, TILE_LENGTH)
            
            # Compute inner = factor * (x + cubic)
            Duplicate(const_vec, factor_val, TILE_LENGTH)
            Mul(temp1, temp2, const_vec, TILE_LENGTH)
            
            # Compute tanh(inner)
            Tanh(temp2, temp1, TILE_LENGTH)
            
            # Compute 1.0 + tanh(inner)
            Duplicate(const_vec, one_val, TILE_LENGTH)
            Add(temp1, const_vec, temp2, TILE_LENGTH)
            
            # Compute scale = 0.5 * (1.0 + tanh(inner))
            Duplicate(const_vec, half_val, TILE_LENGTH)
            Mul(temp2, const_vec, temp1, TILE_LENGTH)
            
            # Compute output z = x * scale
            z_tile = AllocTensor(z_queue)
            Mul(z_tile, x_tile, temp2, TILE_LENGTH)
            
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, TILE_LENGTH, f32)

KERNEL = mingptnewgelu_custom