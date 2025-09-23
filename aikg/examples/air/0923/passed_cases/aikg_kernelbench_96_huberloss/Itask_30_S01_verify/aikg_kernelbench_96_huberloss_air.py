import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_96_huberloss_custom(
    predictions: GlobalTensor[f16],
    targets: GlobalTensor[f16],
    batch: i32,
    dim1: i32,
    z: GlobalTensor[f16],
):
    tile_size: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1
    
    if block_idx < used_cores:
        pipe = Pipe()
        
        # 常量定义
        beta_val: f16 = f16(1.0)
        half_val: f16 = f16(0.5)
        
        # 队列声明
        pred_queue = Queue(VECIN, f16, 1, tile_size)
        target_queue = Queue(VECIN, f16, 1, tile_size)
        
        # 缓冲区声明
        diff_tbuf = TBuf(f16, tile_size)
        abs_diff_tbuf = TBuf(f16, tile_size)
        mask_tbuf = TBuf(u8, tile_size)
        temp_tbuf1 = TBuf(f16, tile_size)
        loss_true_tbuf = TBuf(f16, tile_size)
        loss_false_tbuf = TBuf(f16, tile_size)
        loss_tile_tbuf = TBuf(f16, tile_size)
        beta_const_tbuf = TBuf(f16, tile_size)
        half_const_tbuf = TBuf(f16, tile_size)
        sum_tbuf = TBuf(f16, 16)
        workspace_tbuf = TBuf(f16, 16)
        
        # 获取局部tensor
        diff_vec = Get(diff_tbuf)
        abs_diff_vec = Get(abs_diff_tbuf)
        mask_vec = Get(mask_tbuf)
        temp_vec1 = Get(temp_tbuf1)
        loss_true_vec = Get(loss_true_tbuf)
        loss_false_vec = Get(loss_false_tbuf)
        loss_tile_vec = Get(loss_tile_tbuf)
        beta_const_vec = Get(beta_const_tbuf)
        half_const_vec = Get(half_const_tbuf)
        sum_vec = Get(sum_tbuf)
        workspace_vec = Get(workspace_tbuf)
        
        # 初始化常量tensor
        Duplicate(beta_const_vec, beta_val, tile_size)
        Duplicate(half_const_vec, half_val, tile_size)
        
        total_loss: mut[f16] = f16(0.0)
        
        for batch_idx in range(batch):
            for tile_idx in range(dim1 // tile_size):
                offset: i32 = batch_idx * dim1 + tile_idx * tile_size
                
                # 加载输入tile
                pred_tile = load_input(pred_queue, predictions, offset, tile_size, f16)
                target_tile = load_input(target_queue, targets, offset, tile_size, f16)
                
                # 计算diff = predictions - targets
                Sub(diff_vec, pred_tile, target_tile, tile_size)
                
                # 计算abs_diff = |diff|
                Abs(abs_diff_vec, diff_vec, tile_size)
                
                # 生成mask: abs_diff < beta
                Compare(mask_vec, abs_diff_vec, beta_const_vec, "Enum::LT", tile_size)
                
                # 计算true分支loss: 0.5 * diff^2
                Mul(temp_vec1, diff_vec, diff_vec, tile_size)  # temp_vec1 = diff^2
                Mul(loss_true_vec, temp_vec1, half_const_vec, tile_size)  # loss_true = 0.5 * diff^2
                
                # 计算false分支loss: abs_diff - 0.5
                Sub(loss_false_vec, abs_diff_vec, half_const_vec, tile_size)  # loss_false = abs_diff - 0.5
                
                # 根据mask选择loss
                Select(loss_tile_vec, mask_vec, loss_true_vec, loss_false_vec, "Enum::SEL_MODE_0", tile_size)
                
                # 对loss_tile求和
                ReduceSum(sum_vec, loss_tile_vec, workspace_vec, tile_size)
                tile_sum: f16 = sum_vec[[0]]
                total_loss = total_loss + tile_sum
                
                # 释放输入tile
                FreeTensor(pred_queue, pred_tile)
                FreeTensor(target_queue, target_tile)
        
        # 计算平均损失
        total_elements: i32 = batch * dim1
        avg_loss: f16 = total_loss / f16(total_elements)
        z[[0]] = avg_loss


KERNEL = aikg_kernelbench_96_huberloss_custom