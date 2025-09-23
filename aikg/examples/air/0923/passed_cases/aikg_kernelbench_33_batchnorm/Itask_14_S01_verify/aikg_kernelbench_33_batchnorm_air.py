import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_33_batchnorm_custom(
    x: GlobalTensor[f32],
    batch: i32,
    features: i32,
    dim1: i32,
    dim2: i32,
    z: GlobalTensor[f32],
):
    eps: f32 = 1e-5
    hw_size: i32 = dim1 * dim2
    chw_size: i32 = features * hw_size
    num_elements_per_channel: i32 = batch * hw_size
    
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = features
    
    if blockIdx < USED_CORES:
        c: i32 = blockIdx
        pipe = Pipe()
        
        x_queue = Queue(VECIN, f32, 1, 128)
        z_queue = Queue(VECOUT, f32, 1, 128)
        
        tile_buf = TBuf(f32, 128)
        workspace_buf = TBuf(f32, 16)
        sum_result_buf = TBuf(f32, 16)
        diff_buf = TBuf(f32, 128)
        sq_diff_buf = TBuf(f32, 128)
        mean_vec_buf = TBuf(f32, 128)
        std_vec_buf = TBuf(f32, 128)
        
        tile_data = Get(tile_buf)
        workspace = Get(workspace_buf)
        sum_result = Get(sum_result_buf)
        diff_data = Get(diff_buf)
        sq_diff_data = Get(sq_diff_buf)
        mean_vec = Get(mean_vec_buf)
        std_vec = Get(std_vec_buf)
        
        total_sum: f32 = 0.0
        num_tiles: i32 = num_elements_per_channel // 128
        tiles_per_batch: i32 = hw_size // 128
        
        for tile_idx in range(num_tiles):
            b: i32 = tile_idx // tiles_per_batch
            t: i32 = tile_idx % tiles_per_batch
            s_start: i32 = t * 128
            tile_size: i32 = 128
            global_offset: i32 = b * chw_size + c * hw_size + s_start
            
            x_tile = load_input(x_queue, x, global_offset, tile_size, f32)
            DataCopy(tile_data, x_tile, tile_size)
            ReduceSum(sum_result, tile_data, workspace, tile_size)
            tile_sum: f32 = sum_result[[0]]
            total_sum += tile_sum
            FreeTensor(x_queue, x_tile)
        
        mean_val: f32 = total_sum / f32(num_elements_per_channel)
        
        total_sq_sum: f32 = 0.0
        for tile_idx in range(num_tiles):
            b: i32 = tile_idx // tiles_per_batch
            t: i32 = tile_idx % tiles_per_batch
            s_start: i32 = t * 128
            tile_size: i32 = 128
            global_offset: i32 = b * chw_size + c * hw_size + s_start
            
            x_tile = load_input(x_queue, x, global_offset, tile_size, f32)
            DataCopy(tile_data, x_tile, tile_size)
            Duplicate(mean_vec, mean_val, tile_size)
            Sub(diff_data, tile_data, mean_vec, tile_size)
            Mul(sq_diff_data, diff_data, diff_data, tile_size)
            ReduceSum(sum_result, sq_diff_data, workspace, tile_size)
            tile_sq_sum: f32 = sum_result[[0]]
            total_sq_sum += tile_sq_sum
            FreeTensor(x_queue, x_tile)
        
        variance_val: f32 = total_sq_sum / f32(num_elements_per_channel)
        std_val: f32 = sqrt(variance_val + eps)
        
        for tile_idx in range(num_tiles):
            b: i32 = tile_idx // tiles_per_batch
            t: i32 = tile_idx % tiles_per_batch
            s_start: i32 = t * 128
            tile_size: i32 = 128
            global_offset: i32 = b * chw_size + c * hw_size + s_start
            
            x_tile = load_input(x_queue, x, global_offset, tile_size, f32)
            z_tile = AllocTensor(z_queue)
            Duplicate(mean_vec, mean_val, tile_size)
            Duplicate(std_vec, std_val, tile_size)
            Sub(z_tile, x_tile, mean_vec, tile_size)
            Div(z_tile, z_tile, std_vec, tile_size)
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, global_offset, z_tile, tile_size, f32)


KERNEL = aikg_kernelbench_33_batchnorm_custom