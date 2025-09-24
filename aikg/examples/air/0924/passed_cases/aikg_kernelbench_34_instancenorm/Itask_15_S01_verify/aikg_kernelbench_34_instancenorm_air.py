import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_34_instancenorm_custom(
    x: GlobalTensor[f32],
    batch: i32,
    features: i32,
    dim1: i32,
    dim2: i32,
    z: GlobalTensor[f32],
):
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = batch  # 每个核心处理一个样本
    
    HW: i32 = dim1 * dim2
    TILE_SIZE: i32 = 128
    num_tiles: i32 = HW // TILE_SIZE  # 2048 / 128 = 16
    
    if blockIdx < USED_CORES:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        z_queue = Queue(VECOUT, f32, 1, TILE_SIZE)
        
        # 声明 TBuf
        sum_accum_tbuf = TBuf(f32, TILE_SIZE)
        square_accum_tbuf = TBuf(f32, TILE_SIZE)
        diff_tbuf = TBuf(f32, TILE_SIZE)  # 用于临时差异计算
        workspace_tbuf = TBuf(f32, 16)    # ReduceSum 工作空间
        sum_result_tbuf = TBuf(f32, 16)   # ReduceSum 输出
        means_tbuf = TBuf(f32, 8)         # 存储每个通道的均值
        vars_tbuf = TBuf(f32, 8)          # 存储每个通道的标准差
        scalar_vec_tbuf = TBuf(f32, TILE_SIZE)  # 用于标量向量化
        
        # 获取局部 tensor
        sum_accum = Get(sum_accum_tbuf)
        square_accum = Get(square_accum_tbuf)
        diff = Get(diff_tbuf)
        workspace = Get(workspace_tbuf)
        sum_result = Get(sum_result_tbuf)
        means = Get(means_tbuf)
        vars = Get(vars_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        
        batch_idx: i32 = blockIdx
        base_offset: i32 = batch_idx * features * HW  # 当前样本的起始偏移
        
        for c in range(features):
            channel_offset: i32 = c * HW  # 通道内偏移
            
            # 计算均值
            Duplicate(scalar_vec, 0.0, TILE_SIZE)
            DataCopy(sum_accum, scalar_vec, TILE_SIZE)  # 初始化累加器为0
            
            for t in range(num_tiles):
                offset: i32 = base_offset + channel_offset + t * TILE_SIZE
                x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
                Add(sum_accum, sum_accum, x_tile, TILE_SIZE)
                FreeTensor(x_queue, x_tile)
            
            ReduceSum(sum_result, sum_accum, workspace, TILE_SIZE)
            total_sum: f32 = sum_result[[0]]
            mean_val: f32 = total_sum / f32(HW)  # 除以总元素数
            means[[c]] = mean_val
            
            # 计算方差和标准差
            Duplicate(scalar_vec, 0.0, TILE_SIZE)
            DataCopy(square_accum, scalar_vec, TILE_SIZE)  # 初始化平方累加器
            
            for t in range(num_tiles):
                offset: i32 = base_offset + channel_offset + t * TILE_SIZE
                x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
                Duplicate(scalar_vec, mean_val, TILE_SIZE)
                Sub(diff, x_tile, scalar_vec, TILE_SIZE)  # diff = x - mean
                Mul(diff, diff, diff, TILE_SIZE)          # diff = (x - mean)^2
                Add(square_accum, square_accum, diff, TILE_SIZE)
                FreeTensor(x_queue, x_tile)
            
            ReduceSum(sum_result, square_accum, workspace, TILE_SIZE)
            total_square: f32 = sum_result[[0]]
            variance_val: f32 = total_square / f32(HW)
            std_val: f32 = sqrt(variance_val + 1e-5)  # eps=1e-5
            vars[[c]] = std_val
            
            # 归一化并输出
            for t in range(num_tiles):
                offset: i32 = base_offset + channel_offset + t * TILE_SIZE
                x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
                z_tile = AllocTensor(z_queue)
                
                Duplicate(scalar_vec, mean_val, TILE_SIZE)
                Sub(z_tile, x_tile, scalar_vec, TILE_SIZE)  # z_tile = x - mean
                
                Duplicate(scalar_vec, std_val, TILE_SIZE)
                Div(z_tile, z_tile, scalar_vec, TILE_SIZE)  # z_tile = (x - mean) / std
                
                FreeTensor(x_queue, x_tile)
                store_output(z_queue, z, offset, z_tile, TILE_SIZE, f32)

KERNEL = aikg_kernelbench_34_instancenorm_custom