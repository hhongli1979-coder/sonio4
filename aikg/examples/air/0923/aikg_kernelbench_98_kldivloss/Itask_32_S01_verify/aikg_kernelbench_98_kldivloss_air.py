import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_98_kldivloss_custom(
    predictions: GlobalTensor[f32],
    targets: GlobalTensor[f32],
    batch: i32,
    dim: i32,
    z: GlobalTensor[f32],
):
    TILE_SIZE: i32 = 128
    block_idx = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        pred_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        target_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        
        temp_tbuf1 = TBuf(f32, TILE_SIZE)
        temp_tbuf2 = TBuf(f32, TILE_SIZE)
        temp_tbuf3 = TBuf(f32, TILE_SIZE)
        workspace_tbuf = TBuf(f32, 16)
        sum_vec_tbuf = TBuf(f32, 16)
        
        temp1 = Get(temp_tbuf1)
        temp2 = Get(temp_tbuf2)
        temp3 = Get(temp_tbuf3)
        workspace = Get(workspace_tbuf)
        sum_vec = Get(sum_vec_tbuf)
        
        total_loss: f32 = 0.0
        num_tiles: i32 = dim // TILE_SIZE
        
        for batch_idx in range(batch):
            sample_loss: f32 = 0.0
            base_offset: i32 = batch_idx * dim
            
            for tile_idx in range(num_tiles):
                offset: i32 = base_offset + tile_idx * TILE_SIZE
                
                P = load_input(pred_queue, predictions, offset, TILE_SIZE, f32)
                Ln(temp1, P, TILE_SIZE)
                FreeTensor(pred_queue, P)
                
                T = load_input(target_queue, targets, offset, TILE_SIZE, f32)
                Ln(temp2, T, TILE_SIZE)
                Sub(temp3, temp2, temp1, TILE_SIZE)
                Mul(temp1, T, temp3, TILE_SIZE)
                
                ReduceSum(sum_vec, temp1, workspace, TILE_SIZE)
                tile_sum: f32 = sum_vec[[0]]
                sample_loss += tile_sum
                
                FreeTensor(target_queue, T)
            
            total_loss += sample_loss
        
        total_loss = total_loss / f32(batch)
        z[[0]] = total_loss

KERNEL = aikg_kernelbench_98_kldivloss_custom