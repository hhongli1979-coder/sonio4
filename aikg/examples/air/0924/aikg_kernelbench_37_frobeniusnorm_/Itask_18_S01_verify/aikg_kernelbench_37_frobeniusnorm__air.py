import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_37_frobeniusnorm_custom(x: GlobalTensor[f32], B: i32, F: i32, H: i32, W: i32, z: GlobalTensor[f32]):
    TILE_SIZE: i32 = 128
    block_idx: i32 = GetBlockIdx()
    if block_idx < B:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        z_queue = Queue(VECOUT, f32, 1, TILE_SIZE)
        
        HW: i32 = H * W
        num_tiles: i32 = (HW + TILE_SIZE - 1) // TILE_SIZE
        
        work_tbuf = TBuf(f32, TILE_SIZE)
        sq_tbuf = TBuf(f32, TILE_SIZE)
        reduce_dst_tbuf = TBuf(f32, 1)
        
        work_tensor = Get(work_tbuf)
        sq_tensor = Get(sq_tbuf)
        reduce_dst = Get(reduce_dst_tbuf)
        
        sum_sq: f32 = 0.0
        
        for b in range(B):
            for f in range(F):
                for tile_idx in range(num_tiles):
                    offset_hw: i32 = tile_idx * TILE_SIZE
                    actual_size: i32 = TILE_SIZE
                    if offset_hw + TILE_SIZE > HW:
                        actual_size = HW - offset_hw
                    offset: i32 = b * F * H * W + f * H * W + offset_hw
                    x_tile = load_input(x_queue, x, offset, actual_size, f32)
                    Mul(sq_tensor, x_tile, x_tile, actual_size)
                    ReduceSum(reduce_dst, sq_tensor, work_tensor, actual_size)
                    tile_sum: f32 = reduce_dst[[0]]
                    sum_sq = sum_sq + tile_sum
                    FreeTensor(x_queue, x_tile)
        
        norm: f32 = sqrt(sum_sq)
        
        b: i32 = block_idx
        norm_vec_tbuf = TBuf(f32, TILE_SIZE)
        norm_vec = Get(norm_vec_tbuf)
        Duplicate(norm_vec, norm, TILE_SIZE)
        
        for f in range(F):
            for tile_idx in range(num_tiles):
                offset_hw = tile_idx * TILE_SIZE
                actual_size = TILE_SIZE
                if offset_hw + TILE_SIZE > HW:
                    actual_size = HW - offset_hw
                offset = b * F * H * W + f * H * W + offset_hw
                x_tile = load_input(x_queue, x, offset, actual_size, f32)
                z_tile = AllocTensor(z_queue)
                Div(z_tile, x_tile, norm_vec, actual_size)
                FreeTensor(x_queue, x_tile)
                store_output(z_queue, z, offset, z_tile, actual_size, f32)

KERNEL = aikg_kernelbench_37_frobeniusnorm_custom