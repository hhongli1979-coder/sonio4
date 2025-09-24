import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_38_l1norm_custom(x: GlobalTensor[f32], batch: i32, dim: i32, z: GlobalTensor[f32]):
    block_idx = GetBlockIdx()
    if block_idx < batch:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, 128)
        z_queue = Queue(VECOUT, f32, 1, 128)
        
        acc_tbuf = TBuf(f32, 128)
        workspace_tbuf = TBuf(f32, 16)
        sum_tensor_tbuf = TBuf(f32, 16)
        scalar_vec_tbuf = TBuf(f32, 128)
        abs_tile_tbuf = TBuf(f32, 128)
        
        acc_vec = Get(acc_tbuf)
        workspace = Get(workspace_tbuf)
        sum_tensor = Get(sum_tensor_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        abs_tile = Get(abs_tile_tbuf)
        
        num_tiles: i32 = dim // 128
        
        Duplicate(scalar_vec, 0.0, 128)
        DataCopy(acc_vec, scalar_vec, 128)
        
        for tile_idx in range(num_tiles):
            offset: i32 = block_idx * dim + tile_idx * 128
            x_tile = load_input(x_queue, x, offset, 128, f32)
            Abs(abs_tile, x_tile, 128)
            Add(acc_vec, acc_vec, abs_tile, 128)
            FreeTensor(x_queue, x_tile)
        
        ReduceSum(sum_tensor, acc_vec, workspace, 128)
        sum_abs: f32 = sum_tensor[[0]]
        
        for tile_idx in range(num_tiles):
            offset: i32 = block_idx * dim + tile_idx * 128
            x_tile = load_input(x_queue, x, offset, 128, f32)
            z_tile = AllocTensor(z_queue)
            Duplicate(scalar_vec, sum_abs, 128)
            Div(z_tile, x_tile, scalar_vec, 128)
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, 128, f32)

KERNEL = aikg_kernelbench_38_l1norm_custom