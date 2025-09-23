import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_95_crossentropyloss_custom(
    predictions: GlobalTensor[f32],
    targets: GlobalTensor[i32],
    batch_size: i32,
    num_classes: i32,
    output: GlobalTensor[f32]
):
    TILE_SIZE: i32 = 128
    block_idx = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        pred_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        
        # Declare TBufs
        tile_tbuf = TBuf(f32, TILE_SIZE)
        max_acc_tbuf = TBuf(f32, TILE_SIZE)
        sum_acc_tbuf = TBuf(f32, TILE_SIZE)
        workspace_tbuf = TBuf(f32, 16)
        max_val_tbuf = TBuf(f32, 1)
        sum_exp_tbuf = TBuf(f32, 1)
        log_sum_exp_tbuf = TBuf(f32, 1)
        scalar_vec_tbuf = TBuf(f32, TILE_SIZE)
        
        # Get LocalTensors
        tile = Get(tile_tbuf)
        max_acc = Get(max_acc_tbuf)
        sum_acc = Get(sum_acc_tbuf)
        workspace = Get(workspace_tbuf)
        max_val_vec = Get(max_val_tbuf)
        sum_exp_vec = Get(sum_exp_tbuf)
        log_sum_exp_vec = Get(log_sum_exp_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        
        total_sum: f32 = 0.0
        num_tiles: i32 = num_classes // TILE_SIZE  # Assume divisible
        
        for i in range(batch_size):
            # Compute max value for row i
            Duplicate(max_acc, -3.4e38, TILE_SIZE)
            for tile_idx in range(num_tiles):
                offset: i32 = i * num_classes + tile_idx * TILE_SIZE
                pred_tile = load_input(pred_queue, predictions, offset, TILE_SIZE, f32)
                Max(max_acc, max_acc, pred_tile, TILE_SIZE)
                FreeTensor(pred_queue, pred_tile)
            ReduceMax(max_val_vec, max_acc, workspace, TILE_SIZE)
            max_val: f32 = max_val_vec[[0]]
            
            # Compute sum of exp for row i
            Duplicate(sum_acc, 0.0, TILE_SIZE)
            for tile_idx in range(num_tiles):
                offset: i32 = i * num_classes + tile_idx * TILE_SIZE
                pred_tile = load_input(pred_queue, predictions, offset, TILE_SIZE, f32)
                Duplicate(scalar_vec, max_val, TILE_SIZE)
                Sub(tile, pred_tile, scalar_vec, TILE_SIZE)
                Exp(tile, tile, TILE_SIZE)
                Add(sum_acc, sum_acc, tile, TILE_SIZE)
                FreeTensor(pred_queue, pred_tile)
            ReduceSum(sum_exp_vec, sum_acc, workspace, TILE_SIZE)
            sum_exp: f32 = sum_exp_vec[[0]]
            
            # Compute log(sum_exp)
            sum_exp_vec[[0]] = sum_exp
            Ln(log_sum_exp_vec, sum_exp_vec, 1)
            log_sum_exp: f32 = log_sum_exp_vec[[0]]
            
            # Get target index and corresponding prediction value
            target_index: i32 = targets[[i]]
            pred_val: f32 = predictions[[i * num_classes + target_index]]
            
            # Compute selected value and accumulate
            selected_i: f32 = pred_val - max_val - log_sum_exp
            total_sum = total_sum + selected_i
        
        # Compute loss
        loss: f32 = 0.0 - (total_sum / f32(batch_size))
        output[[0]] = loss

KERNEL = aikg_kernelbench_95_crossentropyloss_custom