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
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = features
    
    spatial_size: i32 = dim1 * dim2
    tile_size: i32 = 128
    num_tiles: i32 = spatial_size // tile_size
    
    if blockIdx < USED_CORES:
        pipe = Pipe()
        c: i32 = blockIdx
        
        x_queue = Queue(VECIN, f32, 1, tile_size)
        z_queue = Queue(VECOUT, f32, 1, tile_size)
        
        scalar_vec_tbuf = TBuf(f32, tile_size)
        diff_tbuf = TBuf(f32, tile_size)
        square_tbuf = TBuf(f32, tile_size)
        workspace_tbuf = TBuf(f32, tile_size)
        sum_tensor_tbuf = TBuf(f32, 16)
        
        scalar_vec = Get(scalar_vec_tbuf)
        diff_tensor = Get(diff_tbuf)
        square_tensor = Get(square_tbuf)
        workspace = Get(workspace_tbuf)
        sum_tensor = Get(sum_tensor_tbuf)
        
        num_elements: i32 = batch * spatial_size
        num_elements_f: f32 = f32(num_elements)
        
        total_sum: f32 = 0.0
        for b in range(batch):
            for s in range(num_tiles):
                offset: i32 = b * (features * spatial_size) + c * spatial_size + s * tile_size
                x_tile = load_input(x_queue, x, offset, tile_size, f32)
                ReduceSum(sum_tensor, x_tile, workspace, tile_size)
                tile_sum: f32 = sum_tensor[[0]]
                total_sum = total_sum + tile_sum
                FreeTensor(x_queue, x_tile)
        
        mean_val: f32 = total_sum / num_elements_f
        
        total_var_sum: f32 = 0.0
        for b in range(batch):
            for s in range(num_tiles):
                offset: i32 = b * (features * spatial_size) + c * spatial_size + s * tile_size
                x_tile = load_input(x_queue, x, offset, tile_size, f32)
                Duplicate(scalar_vec, mean_val, tile_size)
                Sub(diff_tensor, x_tile, scalar_vec, tile_size)
                Mul(square_tensor, diff_tensor, diff_tensor, tile_size)
                ReduceSum(sum_tensor, square_tensor, workspace, tile_size)
                tile_var_sum: f32 = sum_tensor[[0]]
                total_var_sum = total_var_sum + tile_var_sum
                FreeTensor(x_queue, x_tile)
        
        var_val: f32 = total_var_sum / num_elements_f
        std_val: f32 = sqrt(var_val + 1e-5)
        
        for b in range(batch):
            for s in range(num_tiles):
                offset: i32 = b * (features * spatial_size) + c * spatial_size + s * tile_size
                x_tile = load_input(x_queue, x, offset, tile_size, f32)
                z_tile = AllocTensor(z_queue)
                Duplicate(scalar_vec, mean_val, tile_size)
                Sub(z_tile, x_tile, scalar_vec, tile_size)
                Duplicate(scalar_vec, std_val, tile_size)
                Div(z_tile, z_tile, scalar_vec, tile_size)
                FreeTensor(x_queue, x_tile)
                store_output(z_queue, z, offset, z_tile, tile_size, f32)

KERNEL = aikg_kernelbench_33_batchnorm_custom