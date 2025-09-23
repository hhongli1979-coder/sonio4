import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_39_l2norm_custom(x: GlobalTensor[f32], batch: i32, dim: i32, z: GlobalTensor[f32]):
    TILE: i32 = 128
    num_tiles: i32 = dim // TILE  # 假设dim是TILE的倍数
    
    block_idx: i32 = GetBlockIdx()
    if block_idx < batch:
        pipe = Pipe()
        
        x_queue = Queue(VECIN, f32, 1, TILE)
        z_queue = Queue(VECOUT, f32, 1, TILE)
        
        sum_sq_buf = TBuf(f32, 1)
        tmp_sum_buf = TBuf(f32, 1)
        work_buf = TBuf(f32, TILE)
        sq_buf = TBuf(f32, TILE)
        norm_tile_buf = TBuf(f32, TILE)
        
        sum_sq = Get(sum_sq_buf)
        tmp_sum = Get(tmp_sum_buf)
        work = Get(work_buf)
        sq = Get(sq_buf)
        norm_tile = Get(norm_tile_buf)
        
        Duplicate(sum_sq, 0.0, 1)  # 初始化累加器为0
        
        base_offset: i32 = block_idx * dim
        
        # 计算平方和
        for tile_idx in range(num_tiles):
            offset: i32 = base_offset + tile_idx * TILE
            x_tile = load_input(x_queue, x, offset, TILE, f32)
            Mul(sq, x_tile, x_tile, TILE)  # 计算平方
            ReduceSum(tmp_sum, sq, work, TILE)  # 求和当前块
            Add(sum_sq, sum_sq, tmp_sum, 1)  # 累加到总和
            FreeTensor(x_queue, x_tile)
        
        # 计算L2范数
        Sqrt(sum_sq, sum_sq, 1)  # 原地开方
        l2_norm_val: f32 = sum_sq[[0]]  # 提取标量值
        
        # 归一化
        for tile_idx in range(num_tiles):
            offset: i32 = base_offset + tile_idx * TILE
            x_tile = load_input(x_queue, x, offset, TILE, f32)
            z_tile = AllocTensor(z_queue)
            
            Duplicate(norm_tile, l2_norm_val, TILE)  # 广播L2范数到向量
            Div(z_tile, x_tile, norm_tile, TILE)  # 除法归一化
            
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, TILE, f32)

KERNEL = aikg_kernelbench_39_l2norm_custom