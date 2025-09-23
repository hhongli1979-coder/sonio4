import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_38_l1norm_custom(x: GlobalTensor[f32], batch: i32, dim: i32, z: GlobalTensor[f32]):
    block_idx = GetBlockIdx()
    used_cores: i32 = batch

    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, 128)
        z_queue = Queue(VECOUT, f32, 1, 128)

        abs_tbuf = TBuf(f32, 128)
        sum_result_tbuf = TBuf(f32, 16)
        work_tbuf = TBuf(f32, 16)
        scalar_tbuf = TBuf(f32, 128)

        abs_vec = Get(abs_tbuf)
        sum_result = Get(sum_result_tbuf)
        work = Get(work_tbuf)
        scalar_vec = Get(scalar_tbuf)

        b: i32 = block_idx
        l1_norm: f32 = 0.0
        num_tiles: i32 = dim // 128

        for tile_idx in range(num_tiles):
            offset: i32 = b * dim + tile_idx * 128
            x_tile = load_input(x_queue, x, offset, 128, f32)
            Abs(abs_vec, x_tile, 128)
            ReduceSum(sum_result, abs_vec, work, 128)
            block_sum: f32 = sum_result[[0]]
            l1_norm = l1_norm + block_sum
            FreeTensor(x_queue, x_tile)

        for tile_idx in range(num_tiles):
            offset: i32 = b * dim + tile_idx * 128
            x_tile = load_input(x_queue, x, offset, 128, f32)
            z_tile = AllocTensor(z_queue)
            Duplicate(scalar_vec, l1_norm, 128)
            Div(z_tile, x_tile, scalar_vec, 128)
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, 128, f32)

KERNEL = aikg_kernelbench_38_l1norm_custom