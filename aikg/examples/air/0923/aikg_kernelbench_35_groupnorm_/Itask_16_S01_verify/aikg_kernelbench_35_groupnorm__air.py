import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_35_groupnorm_custom(
    x: GlobalTensor[f32],
    batch_size: i32,
    num_features: i32,
    dim1: i32,
    dim2: i32,
    z: GlobalTensor[f32]
):
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = 16
    
    G: i32 = 8
    groupsize: i32 = num_features // G
    H: i32 = dim1
    W: i32 = dim2
    N_per_group: i32 = groupsize * H * W
    total_groups: i32 = batch_size * G
    groups_per_core: i32 = total_groups // USED_CORES
    tile_size: i32 = 128
    num_tiles_per_group: i32 = N_per_group // tile_size
    
    if blockIdx < USED_CORES:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, tile_size)
        z_queue = Queue(VECOUT, f32, 1, tile_size)
        
        sum_accum_tbuf = TBuf(f32, tile_size)
        square_diff_tbuf = TBuf(f32, tile_size)
        diff_tile_tbuf = TBuf(f32, tile_size)
        scalar_vec_tbuf = TBuf(f32, tile_size)
        sum_tensor_tbuf = TBuf(f32, 16)
        workspace_tbuf = TBuf(f32, 16)
        
        sum_accum = Get(sum_accum_tbuf)
        square_diff = Get(square_diff_tbuf)
        diff_tile = Get(diff_tile_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        sum_tensor = Get(sum_tensor_tbuf)
        workspace = Get(workspace_tbuf)
        
        start_group_idx: i32 = blockIdx * groups_per_core
        end_group_idx: i32 = start_group_idx + groups_per_core
        
        for group_idx in range(start_group_idx, end_group_idx):
            b: i32 = group_idx // G
            g: i32 = group_idx % G
            base_offset: i32 = b * (num_features * H * W) + g * groupsize * H * W
            
            total_sum: f32 = 0.0
            for tile_idx in range(0, N_per_group, tile_size):
                offset_tile: i32 = base_offset + tile_idx
                x_tile = load_input(x_queue, x, offset_tile, tile_size, f32)
                ReduceSum(sum_tensor, x_tile, workspace, tile_size)
                tile_sum: f32 = sum_tensor[[0]]
                total_sum = total_sum + tile_sum
                FreeTensor(x_queue, x_tile)
            
            mean_val: f32 = total_sum / f32(N_per_group)
            
            total_var: f32 = 0.0
            for tile_idx in range(0, N_per_group, tile_size):
                offset_tile: i32 = base_offset + tile_idx
                x_tile = load_input(x_queue, x, offset_tile, tile_size, f32)
                Duplicate(scalar_vec, mean_val, tile_size)
                Sub(diff_tile, x_tile, scalar_vec, tile_size)
                Mul(square_diff, diff_tile, diff_tile, tile_size)
                ReduceSum(sum_tensor, square_diff, workspace, tile_size)
                tile_var_sum: f32 = sum_tensor[[0]]
                total_var = total_var + tile_var_sum
                FreeTensor(x_queue, x_tile)
            
            variance_val: f32 = total_var / f32(N_per_group)
            std_val: f32 = sqrt(variance_val + 1e-5)
            
            for tile_idx in range(0, N_per_group, tile_size):
                offset_tile: i32 = base_offset + tile_idx
                x_tile = load_input(x_queue, x, offset_tile, tile_size, f32)
                z_tile = AllocTensor(z_queue)
                Duplicate(scalar_vec, mean_val, tile_size)
                Sub(z_tile, x_tile, scalar_vec, tile_size)
                Duplicate(scalar_vec, std_val, tile_size)
                Div(z_tile, z_tile, scalar_vec, tile_size)
                FreeTensor(x_queue, x_tile)
                store_output(z_queue, z, offset_tile, z_tile, tile_size, f32)

KERNEL = aikg_kernelbench_35_groupnorm_custom