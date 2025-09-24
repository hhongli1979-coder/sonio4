import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_95_crossentropyloss_custom(
    predictions: GlobalTensor[f32],
    targets: GlobalTensor[i32],
    batch: i32,
    num_classes: i32,
    z: GlobalTensor[f32],
):
    TILE_SIZE: i32 = 128
    block_idx = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        predictions_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        
        row_tbuf = TBuf(f32, TILE_SIZE)
        temp_tbuf = TBuf(f32, TILE_SIZE)
        acc_max_tbuf = TBuf(f32, TILE_SIZE)
        acc_sum_tbuf = TBuf(f32, TILE_SIZE)
        workspace_tbuf = TBuf(f32, 16)
        max_val_tbuf = TBuf(f32, 1)
        sum_val_tbuf = TBuf(f32, 1)
        scalar_tbuf = TBuf(f32, TILE_SIZE)
        
        row_tile = Get(row_tbuf)
        temp_tile = Get(temp_tbuf)
        acc_max = Get(acc_max_tbuf)
        acc_sum = Get(acc_sum_tbuf)
        workspace = Get(workspace_tbuf)
        max_val_vec = Get(max_val_tbuf)
        sum_val_vec = Get(sum_val_tbuf)
        scalar_vec = Get(scalar_tbuf)
        
        total_loss_sum: f32 = 0.0
        
        for i in range(batch):
            offset: i32 = i * num_classes
            predictions_tile = load_input(predictions_queue, predictions, offset, num_classes, f32)
            
            Duplicate(scalar_vec, -3.4e38, num_classes)
            DataCopy(acc_max, scalar_vec, num_classes)
            Max(acc_max, acc_max, predictions_tile, num_classes)
            ReduceMax(max_val_vec, acc_max, workspace, num_classes)
            max_val: f32 = max_val_vec[[0]]
            
            Duplicate(scalar_vec, max_val, num_classes)
            Sub(temp_tile, predictions_tile, scalar_vec, num_classes)
            Exp(temp_tile, temp_tile, num_classes)
            
            Duplicate(scalar_vec, 0.0, num_classes)
            DataCopy(acc_sum, scalar_vec, num_classes)
            Add(acc_sum, acc_sum, temp_tile, num_classes)
            ReduceSum(sum_val_vec, acc_sum, workspace, num_classes)
            sum_exp: f32 = sum_val_vec[[0]]
            
            log_sum_exp_vec = Get(sum_val_tbuf)
            log_sum_exp_vec[[0]] = sum_exp
            Ln(log_sum_exp_vec, log_sum_exp_vec, 1)
            log_sum_exp: f32 = log_sum_exp_vec[[0]]
            
            target_index: i32 = targets[[i]]
            p_t: f32 = predictions_tile[[target_index]]
            
            log_softmax_t: f32 = p_t - max_val - log_sum_exp
            total_loss_sum = total_loss_sum + log_softmax_t
            
            FreeTensor(predictions_queue, predictions_tile)
        
        avg_loss: f32 = total_loss_sum / f32(batch)
        loss: f32 = 0.0 - avg_loss
        z[[0]] = loss

KERNEL = aikg_kernelbench_95_crossentropyloss_custom