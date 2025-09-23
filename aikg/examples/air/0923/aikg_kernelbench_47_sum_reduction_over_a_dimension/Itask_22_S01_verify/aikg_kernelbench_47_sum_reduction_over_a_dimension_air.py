import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_47_sum_reduction_over_a_dimension_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = batch
    if block_idx < used_cores:
        pipe = Pipe()
        tile_size: i32 = 128
        num_tiles: i32 = dim2 // tile_size
        
        x_queue = Queue(VECIN, f32, 1, tile_size)
        z_queue = Queue(VECOUT, f32, 1, tile_size)
        
        batch_idx: i32 = block_idx
        
        for tile_idx in range(num_tiles):
            tile_start: i32 = tile_idx * tile_size
            acc_tile = AllocTensor(z_queue)
            Duplicate(acc_tile, 0.0, tile_size)
            
            for row in range(dim1):
                offset_x: i32 = batch_idx * dim1 * dim2 + row * dim2 + tile_start
                x_tile = load_input(x_queue, x, offset_x, tile_size, f32)
                Add(acc_tile, acc_tile, x_tile, tile_size)
                FreeTensor(x_queue, x_tile)
            
            offset_z: i32 = batch_idx * dim2 + tile_start
            store_output(z_queue, z, offset_z, acc_tile, tile_size, f32)

KERNEL = aikg_kernelbench_47_sum_reduction_over_a_dimension_custom