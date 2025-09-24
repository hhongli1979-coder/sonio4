import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_35_groupnorm_custom(x: GlobalTensor[f32], batch: i32, channels: i32, height: i32, width: i32, z: GlobalTensor[f32]):
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = batch
    
    if blockIdx < USED_CORES:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, 128)
        z_queue = Queue(VECOUT, f32, 1, 128)
        batch_idx: i32 = blockIdx
        
        total_elements_per_batch: i32 = channels * height * width
        groups: i32 = 8
        channels_per_group: i32 = channels // groups
        group_size: i32 = channels_per_group * height * width
        tiles_per_group: i32 = group_size // 128
        
        means_tbuf = TBuf(f32, 8)
        vars_tbuf = TBuf(f32, 8)
        scalar_vec_tbuf = TBuf(f32, 128)
        workspace_tbuf = TBuf(f32, 16)
        sum_tensor_tbuf = TBuf(f32, 16)
        temp1_tbuf = TBuf(f32, 128)
        temp2_tbuf = TBuf(f32, 128)
        
        means = Get(means_tbuf)
        vars = Get(vars_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        workspace = Get(workspace_tbuf)
        sum_tensor = Get(sum_tensor_tbuf)
        temp1 = Get(temp1_tbuf)
        temp2 = Get(temp2_tbuf)
        
        for g in range(groups):
            sum_val: f32 = 0.0
            for t in range(tiles_per_group):
                offset: i32 = batch_idx * total_elements_per_batch + g * group_size + t * 128
                x_tile = load_input(x_queue, x, offset, 128, f32)
                ReduceSum(sum_tensor, x_tile, workspace, 128)
                tile_sum: f32 = sum_tensor[[0]]
                sum_val = sum_val + tile_sum
                FreeTensor(x_queue, x_tile)
            
            mean_val: f32 = sum_val / f32(group_size)
            means[[g]] = mean_val
            
            sum_sq_val: f32 = 0.0
            for t in range(tiles_per_group):
                offset: i32 = batch_idx * total_elements_per_batch + g * group_size + t * 128
                x_tile = load_input(x_queue, x, offset, 128, f32)
                Duplicate(scalar_vec, mean_val, 128)
                Sub(temp1, x_tile, scalar_vec, 128)
                Mul(temp2, temp1, temp1, 128)
                ReduceSum(sum_tensor, temp2, workspace, 128)
                tile_sq_sum: f32 = sum_tensor[[0]]
                sum_sq_val = sum_sq_val + tile_sq_sum
                FreeTensor(x_queue, x_tile)
            
            var_val: f32 = sum_sq_val / f32(group_size)
            std_val: f32 = sqrt(var_val + 1e-5)
            vars[[g]] = std_val
        
        for g in range(groups):
            mean_val: f32 = means[[g]]
            std_val: f32 = vars[[g]]
            for t in range(tiles_per_group):
                offset: i32 = batch_idx * total_elements_per_batch + g * group_size + t * 128
                x_tile = load_input(x_queue, x, offset, 128, f32)
                z_tile = AllocTensor(z_queue)
                Duplicate(scalar_vec, mean_val, 128)
                Sub(temp1, x_tile, scalar_vec, 128)
                Duplicate(scalar_vec, std_val, 128)
                Div(z_tile, temp1, scalar_vec, 128)
                FreeTensor(x_queue, x_tile)
                store_output(z_queue, z, offset, z_tile, 128, f32)

KERNEL = aikg_kernelbench_35_groupnorm_custom