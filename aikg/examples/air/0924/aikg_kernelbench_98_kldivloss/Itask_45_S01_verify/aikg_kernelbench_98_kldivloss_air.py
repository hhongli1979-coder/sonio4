import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_98_kldivloss_custom(
    predictions: GlobalTensor[f32],
    targets: GlobalTensor[f32],
    batch: i32,
    dim: i32,
    z: GlobalTensor[f32]
):
    TILE_SIZE: i32 = 128
    block_idx = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        pred_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        target_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        num_tiles: i32 = dim // TILE_SIZE
        
        log_pred_buf = TBuf(f32, TILE_SIZE)
        log_target_buf = TBuf(f32, TILE_SIZE)
        term_buf = TBuf(f32, TILE_SIZE)
        work_buf = TBuf(f32, 16)
        sum_buf = TBuf(f32, 1)
        
        log_pred_tile = Get(log_pred_buf)
        log_target_tile = Get(log_target_buf)
        term_tile = Get(term_buf)
        work_tensor = Get(work_buf)
        sum_vec = Get(sum_buf)
        
        total_loss: f32 = 0.0
        
        for sample_idx in range(batch):
            S1_sum: f32 = 0.0
            S2_sum: f32 = 0.0
            base_offset: i32 = sample_idx * dim
            
            for tile_idx in range(num_tiles):
                offset: i32 = base_offset + tile_idx * TILE_SIZE
                pred_tile = load_input(pred_queue, predictions, offset, TILE_SIZE, f32)
                target_tile = load_input(target_queue, targets, offset, TILE_SIZE, f32)
                
                Ln(log_pred_tile, pred_tile, TILE_SIZE)
                Ln(log_target_tile, target_tile, TILE_SIZE)
                
                Mul(term_tile, target_tile, log_target_tile, TILE_SIZE)
                ReduceSum(sum_vec, term_tile, work_tensor, TILE_SIZE)
                term1_sum: f32 = sum_vec[[0]]
                S1_sum = S1_sum + term1_sum
                
                Mul(term_tile, target_tile, log_pred_tile, TILE_SIZE)
                ReduceSum(sum_vec, term_tile, work_tensor, TILE_SIZE)
                term2_sum: f32 = sum_vec[[0]]
                S2_sum = S2_sum + term2_sum
                
                FreeTensor(pred_queue, pred_tile)
                FreeTensor(target_queue, target_tile)
            
            sample_loss: f32 = S1_sum - S2_sum
            total_loss = total_loss + sample_loss
        
        avg_loss: f32 = total_loss / f32(batch)
        z[[0]] = avg_loss

KERNEL = aikg_kernelbench_98_kldivloss_custom