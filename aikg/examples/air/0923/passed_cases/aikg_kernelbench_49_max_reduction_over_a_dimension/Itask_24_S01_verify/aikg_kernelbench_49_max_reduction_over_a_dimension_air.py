import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_49_max_reduction_over_a_dimension_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx: i32 = GetBlockIdx()
    if block_idx < batch:
        pipe = Pipe()
        tile_size: i32 = 128  # TILE_LENGTH
        x_queue = Queue(VECIN, f32, 1, tile_size)
        z_queue = Queue(VECOUT, f32, 1, tile_size)
        max_buf_tbuf = TBuf(f32, tile_size)
        max_buf = Get(max_buf_tbuf)
        init_val: f32 = 0.0 - 1e10  # 很小的值，避免负号
        num_tiles: i32 = (dim2 + tile_size - 1) // tile_size
        for tile_idx in range(num_tiles):
            j_start: i32 = tile_idx * tile_size
            j_end: i32 = min(j_start + tile_size, dim2)
            actual_tile_size: i32 = j_end - j_start
            Duplicate(max_buf, init_val, tile_size)  # 初始化max_buf
            for i in range(dim1):
                offset: i32 = block_idx * dim1 * dim2 + i * dim2 + j_start
                x_tile = load_input(x_queue, x, offset, actual_tile_size, f32)
                Max(max_buf, max_buf, x_tile, actual_tile_size)
                FreeTensor(x_queue, x_tile)
            z_tile = AllocTensor(z_queue)
            DataCopy(z_tile, max_buf, actual_tile_size)
            output_offset: i32 = block_idx * dim2 + j_start
            store_output(z_queue, z, output_offset, z_tile, actual_tile_size, f32)

KERNEL = aikg_kernelbench_49_max_reduction_over_a_dimension_custom