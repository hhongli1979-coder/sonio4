import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_97_cosinesimilarityloss_custom(
    predictions: GlobalTensor[f32],
    targets: GlobalTensor[f32],
    batch: i32,
    dim1: i32,
    z: GlobalTensor[f32]
):
    tile_size: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1

    if block_idx < used_cores:
        pipe = Pipe()

        # 声明队列
        pred_queue = Queue(VECIN, f32, 1, tile_size)
        target_queue = Queue(VECIN, f32, 1, tile_size)

        # 声明TBuf
        dot_tile_tbuf = TBuf(f32, tile_size)
        pred_sq_tile_tbuf = TBuf(f32, tile_size)
        target_sq_tile_tbuf = TBuf(f32, tile_size)
        sum_workspace_tbuf = TBuf(f32, 16)
        sum_result_tbuf = TBuf(f32, 16)

        # 获取LocalTensor
        dot_tile = Get(dot_tile_tbuf)
        pred_sq_tile = Get(pred_sq_tile_tbuf)
        target_sq_tile = Get(target_sq_tile_tbuf)
        sum_workspace = Get(sum_workspace_tbuf)
        sum_result = Get(sum_result_tbuf)

        total_loss: mut[f32] = 0.0
        num_tiles: i32 = dim1 // tile_size

        for batch_idx in range(batch):
            dot_product_batch: mut[f32] = 0.0
            norm_p_sq_batch: mut[f32] = 0.0
            norm_t_sq_batch: mut[f32] = 0.0

            for tile_idx in range(num_tiles):
                offset: i32 = batch_idx * dim1 + tile_idx * tile_size

                # 加载tile
                pred_tile = load_input(pred_queue, predictions, offset, tile_size, f32)
                target_tile = load_input(target_queue, targets, offset, tile_size, f32)

                # 计算点积部分
                Mul(dot_tile, pred_tile, target_tile, tile_size)
                ReduceSum(sum_result, dot_tile, sum_workspace, tile_size)
                dot_val: f32 = sum_result[[0]]
                dot_product_batch = dot_product_batch + dot_val

                # 计算pred平方和
                Mul(pred_sq_tile, pred_tile, pred_tile, tile_size)
                ReduceSum(sum_result, pred_sq_tile, sum_workspace, tile_size)
                pred_sq_val: f32 = sum_result[[0]]
                norm_p_sq_batch = norm_p_sq_batch + pred_sq_val

                # 计算target平方和
                Mul(target_sq_tile, target_tile, target_tile, tile_size)
                ReduceSum(sum_result, target_sq_tile, sum_workspace, tile_size)
                target_sq_val: f32 = sum_result[[0]]
                norm_t_sq_batch = norm_t_sq_batch + target_sq_val

                # 释放tensor
                FreeTensor(pred_queue, pred_tile)
                FreeTensor(target_queue, target_tile)

            # 计算L2范数，防止除以零
            epsilon: f32 = 1e-8
            norm_p: f32 = sqrt(norm_p_sq_batch)
            norm_t: f32 = sqrt(norm_t_sq_batch)
            denominator: f32 = norm_p * norm_t
            if denominator < epsilon:
                denominator = epsilon

            cosine_sim: f32 = dot_product_batch / denominator
            loss_val: f32 = 1.0 - cosine_sim
            total_loss = total_loss + loss_val

        avg_loss: f32 = total_loss / batch
        z[[0]] = avg_loss

KERNEL = aikg_kernelbench_97_cosinesimilarityloss_custom