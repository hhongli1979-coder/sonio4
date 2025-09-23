import numpy as np

from pyair.api import *

@air_kernel
def frobenius_norm_custom(x: GlobalTensor[f32], batch: i32, features: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        tile_size: i32 = 128
        total_elements: i32 = batch * features * dim1 * dim2
        num_tiles: i32 = total_elements // tile_size  # 正好整除，无边界问题
        
        x_queue = Queue(VECIN, f32, 1, tile_size)
        z_queue = Queue(VECOUT, f32, 1, tile_size)
        
        acc_tbuf = TBuf(f32, 1)
        acc_vec = Get(acc_tbuf)
        work_tbuf = TBuf(f32, tile_size)
        work_vec = Get(work_tbuf)
        sq_tbuf = TBuf(f32, tile_size)
        sq_vec = Get(sq_tbuf)
        temp_sum_tbuf = TBuf(f32, 1)
        temp_sum_vec = Get(temp_sum_tbuf)
        norm_vec_tbuf = TBuf(f32, tile_size)
        norm_vec = Get(norm_vec_tbuf)
        
        Duplicate(acc_vec, 0.0, 1)
        
        for i in range(num_tiles):
            offset: i32 = i * tile_size
            x_tile = load_input(x_queue, x, offset, tile_size, f32)
            Mul(sq_vec, x_tile, x_tile, tile_size)
            ReduceSum(temp_sum_vec, sq_vec, work_vec, tile_size)
            temp_sum_val: f32 = temp_sum_vec[[0]]
            acc_val: f32 = acc_vec[[0]]
            new_acc: f32 = acc_val + temp_sum_val
            acc_vec[[0]] = new_acc
            FreeTensor(x_queue, x_tile)
        
        acc_final: f32 = acc_vec[[0]]
        norm_val: f32 = sqrt(acc_final)
        
        for i in range(num_tiles):
            offset: i32 = i * tile_size
            x_tile = load_input(x_queue, x, offset, tile_size, f32)
            z_tile = AllocTensor(z_queue)
            Duplicate(norm_vec, norm_val, tile_size)
            Div(z_tile, x_tile, norm_vec, tile_size)
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, tile_size, f32)

KERNEL = frobenius_norm_custom