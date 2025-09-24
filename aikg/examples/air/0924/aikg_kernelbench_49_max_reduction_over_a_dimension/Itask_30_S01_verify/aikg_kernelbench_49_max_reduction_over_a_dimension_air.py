import numpy as np

from pyair.api import *

TILE_LENGTH: i32 = 128

@air_kernel
def aikg_kernelbench_49_max_reduction_over_a_dimension_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx = GetBlockIdx()
    used_cores: i32 = batch  # 使用batch数量作为核心数，每个核心处理一个batch
    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, TILE_LENGTH)  # 输入队列，块大小为128
        z_queue = Queue(VECOUT, f32, 1, TILE_LENGTH)  # 输出队列，块大小为128

        batch_idx: i32 = block_idx  # 当前核心处理的batch索引

        # 对dim2维度进行分块处理
        for dim2_start in range(0, dim2, TILE_LENGTH):
            # 计算当前块的实际大小
            current_tile_size: i32 = TILE_LENGTH
            if dim2_start + TILE_LENGTH > dim2:
                current_tile_size = dim2 - dim2_start

            # 分配输出tile并初始化为极小值
            z_tile = AllocTensor(z_queue)
            init_val: f32 = 0.0 - 1e10  # 使用0.0 - 1e10避免负号
            Duplicate(z_tile, init_val, current_tile_size)

            # 对dim1维度进行分块归约
            for dim1_start in range(0, dim1, TILE_LENGTH):
                # 计算输入偏移量
                offset: i32 = batch_idx * dim1 * dim2 + dim1_start * dim2 + dim2_start
                # 加载输入tile
                x_tile = load_input(x_queue, x, offset, current_tile_size, f32)
                # 更新最大值
                Max(z_tile, z_tile, x_tile, current_tile_size)
                # 释放输入tile
                FreeTensor(x_queue, x_tile)

            # 计算输出偏移并存储结果
            output_offset: i32 = batch_idx * dim2 + dim2_start
            store_output(z_queue, z, output_offset, z_tile, current_tile_size, f32)

KERNEL = aikg_kernelbench_49_max_reduction_over_a_dimension_custom