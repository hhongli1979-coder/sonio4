import numpy as np

from pyair.api import *

@air_kernel
def rmsnorm_custom(x: GlobalTensor[f32], B: i32, C: i32, H: i32, W: i32, z: GlobalTensor[f32]):
    HW: i32 = H * W
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = B

    if blockIdx < USED_CORES:
        pipe = Pipe()
        TILE: i32 = 128
        x_queue = Queue(VECIN, f32, 1, TILE)
        z_queue = Queue(VECOUT, f32, 1, TILE)
        batch_idx: i32 = blockIdx
        num_tiles: i32 = (HW + TILE - 1) // TILE

        sum_sq_tbuf = TBuf(f32, TILE)
        sq_tbuf = TBuf(f32, TILE)
        mean_tbuf = TBuf(f32, TILE)
        mean_eps_tbuf = TBuf(f32, TILE)
        rms_tbuf = TBuf(f32, TILE)
        scalar_vec_tbuf = TBuf(f32, TILE)

        sum_sq = Get(sum_sq_tbuf)
        sq = Get(sq_tbuf)
        mean = Get(mean_tbuf)
        mean_eps = Get(mean_eps_tbuf)
        rms = Get(rms_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)

        base: i32 = batch_idx * C * HW

        for tile_idx in range(num_tiles):
            start: i32 = tile_idx * TILE
            tile_size: i32 = TILE
            if tile_idx == num_tiles - 1:
                tile_size = HW - start

            Duplicate(sum_sq, 0.0, tile_size)

            for c in range(C):
                offset: i32 = base + c * HW + start
                x_tile = load_input(x_queue, x, offset, tile_size, f32)
                Mul(sq, x_tile, x_tile, tile_size)
                Add(sum_sq, sum_sq, sq, tile_size)
                FreeTensor(x_queue, x_tile)

            Duplicate(scalar_vec, f32(C), tile_size)
            Div(mean, sum_sq, scalar_vec, tile_size)

            eps_val: f32 = 1e-5
            Duplicate(scalar_vec, eps_val, tile_size)
            Add(mean_eps, mean, scalar_vec, tile_size)

            Sqrt(rms, mean_eps, tile_size)

            for c in range(C):
                offset = base + c * HW + start
                x_tile = load_input(x_queue, x, offset, tile_size, f32)
                z_tile = AllocTensor(z_queue)
                Div(z_tile, x_tile, rms, tile_size)
                FreeTensor(x_queue, x_tile)
                store_output(z_queue, z, offset, z_tile, tile_size, f32)

KERNEL = rmsnorm_custom