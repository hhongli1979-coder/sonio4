import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_100_hingeloss_custom(
    predictions: GlobalTensor[f32],
    targets: GlobalTensor[f32],
    dim0: i32,
    dim1: i32,
    z: GlobalTensor[f32],
):
    total_size: i32 = dim0 * dim1
    tile_size: i32 = 128
    num_tiles: i32 = (total_size + tile_size - 1) // tile_size
    
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        
        pred_queue = Queue(VECIN, f32, 1, tile_size)
        target_queue = Queue(VECIN, f32, 1, tile_size)
        
        product_tbuf = TBuf(f32, tile_size)
        loss_tbuf = TBuf(f32, tile_size)
        relu_tbuf = TBuf(f32, tile_size)
        one_tbuf = TBuf(f32, tile_size)
        zero_tbuf = TBuf(f32, tile_size)
        sum_tbuf = TBuf(f32, 16)
        workspace_tbuf = TBuf(f32, 16)
        
        product_tile = Get(product_tbuf)
        loss_tile = Get(loss_tbuf)
        relu_tile = Get(relu_tbuf)
        one_vec = Get(one_tbuf)
        zero_vec = Get(zero_tbuf)
        sum_tensor = Get(sum_tbuf)
        workspace = Get(workspace_tbuf)
        
        total_sum: mut[f32] = 0.0
        
        for tile_idx in range(num_tiles):
            offset: i32 = tile_idx * tile_size
            actual_tile_size: i32 = tile_size
            if offset + tile_size > total_size:
                actual_tile_size = total_size - offset
            
            pred_tile = load_input(pred_queue, predictions, offset, actual_tile_size, f32)
            target_tile = load_input(target_queue, targets, offset, actual_tile_size, f32)
            
            Duplicate(one_vec, 1.0, actual_tile_size)
            Duplicate(zero_vec, 0.0, actual_tile_size)
            
            Mul(product_tile, pred_tile, target_tile, actual_tile_size)
            Sub(loss_tile, one_vec, product_tile, actual_tile_size)
            Max(relu_tile, loss_tile, zero_vec, actual_tile_size)
            
            ReduceSum(sum_tensor, relu_tile, workspace, actual_tile_size)
            tile_sum: f32 = sum_tensor[[0]]
            total_sum = total_sum + tile_sum
            
            FreeTensor(pred_queue, pred_tile)
            FreeTensor(target_queue, target_tile)
        
        mean_loss: f32 = total_sum / f32(total_size)
        z[[0]] = mean_loss

KERNEL = aikg_kernelbench_100_hingeloss_custom