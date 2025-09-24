import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_39_l2norm_custom(x: GlobalTensor[f32], batch: i32, dim: i32, z: GlobalTensor[f32]):
    TILE: i32 = 128
    num_tiles: i32 = dim // TILE
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = batch

    if blockIdx < USED_CORES:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, TILE)
        z_queue = Queue(VECOUT, f32, 1, TILE)

        acc_tbuf = TBuf(f32, 1)
        acc = Get(acc_tbuf)
        sum_tile_tbuf = TBuf(f32, 1)
        sum_tile = Get(sum_tile_tbuf)
        work_tbuf = TBuf(f32, TILE)
        work_tensor = Get(work_tbuf)
        sq_tbuf = TBuf(f32, TILE)
        sq = Get(sq_tbuf)
        norm_tbuf = TBuf(f32, 1)
        norm = Get(norm_tbuf)
        norm_vec_tbuf = TBuf(f32, TILE)
        norm_vec = Get(norm_vec_tbuf)

        Duplicate(acc, 0.0, 1)

        base_offset: i32 = blockIdx * dim

        for i in range(num_tiles):
            offset: i32 = base_offset + i * TILE
            x_tile = load_input(x_queue, x, offset, TILE, f32)
            Mul(sq, x_tile, x_tile, TILE)
            ReduceSum(sum_tile, sq, work_tensor, TILE)
            Add(acc, acc, sum_tile, 1)
            FreeTensor(x_queue, x_tile)

        Sqrt(norm, acc, 1)
        norm_val: f32 = norm[[0]]
        Duplicate(norm_vec, norm_val, TILE)

        for i in range(num_tiles):
            offset: i32 = base_offset + i * TILE
            x_tile = load_input(x_queue, x, offset, TILE, f32)
            z_tile = AllocTensor(z_queue)
            Div(z_tile, x_tile, norm_vec, TILE)
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, TILE, f32)

KERNEL = aikg_kernelbench_39_l2norm_custom