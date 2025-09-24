import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_99_tripletmarginloss_custom(
    anchor: GlobalTensor[f16],
    positive: GlobalTensor[f16],
    negative: GlobalTensor[f16],
    dim0: i32,
    dim1: i32,
    z: GlobalTensor[f16]
):
    tile_size: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1
    
    if block_idx < used_cores:
        pipe = Pipe()
        total_loss: mut[f16] = f16(0.0)
        margin: f16 = f16(1.0)
        zero: f16 = f16(0.0)
        num_tiles: i32 = dim1 // tile_size
        
        anchor_que = Queue(VECIN, f16, 1, tile_size)
        positive_que = Queue(VECIN, f16, 1, tile_size)
        negative_que = Queue(VECIN, f16, 1, tile_size)
        
        diff_tbuf = TBuf(f16, tile_size)
        sq_tbuf = TBuf(f16, tile_size)
        sum_tbuf = TBuf(f16, 16)
        workspace_tbuf = TBuf(f16, 16)
        sqrt_in_tbuf = TBuf(f16, 1)
        sqrt_out_tbuf = TBuf(f16, 1)
        
        diff_tile = Get(diff_tbuf)
        sq_tile = Get(sq_tbuf)
        sum_tensor = Get(sum_tbuf)
        workspace = Get(workspace_tbuf)
        sqrt_in = Get(sqrt_in_tbuf)
        sqrt_out = Get(sqrt_out_tbuf)
        
        for batch_idx in range(dim0):
            d_ap_sq: mut[f16] = f16(0.0)
            d_an_sq: mut[f16] = f16(0.0)
            batch_offset: i32 = batch_idx * dim1
            
            for tile_idx in range(num_tiles):
                tile_offset: i32 = batch_offset + tile_idx * tile_size
                
                anchor_tile = load_input(anchor_que, anchor, tile_offset, tile_size, f16)
                positive_tile = load_input(positive_que, positive, tile_offset, tile_size, f16)
                negative_tile = load_input(negative_que, negative, tile_offset, tile_size, f16)
                
                Sub(diff_tile, anchor_tile, positive_tile, tile_size)
                Mul(sq_tile, diff_tile, diff_tile, tile_size)
                ReduceSum(sum_tensor, sq_tile, workspace, tile_size)
                sum_val_ap: f16 = sum_tensor[[0]]
                d_ap_sq = d_ap_sq + sum_val_ap
                
                Sub(diff_tile, anchor_tile, negative_tile, tile_size)
                Mul(sq_tile, diff_tile, diff_tile, tile_size)
                ReduceSum(sum_tensor, sq_tile, workspace, tile_size)
                sum_val_an: f16 = sum_tensor[[0]]
                d_an_sq = d_an_sq + sum_val_an
                
                FreeTensor(anchor_que, anchor_tile)
                FreeTensor(positive_que, positive_tile)
                FreeTensor(negative_que, negative_tile)
            
            sqrt_in[[0]] = d_ap_sq
            Sqrt(sqrt_out, sqrt_in, 1)
            d_ap: f16 = sqrt_out[[0]]
            
            sqrt_in[[0]] = d_an_sq
            Sqrt(sqrt_out, sqrt_in, 1)
            d_an: f16 = sqrt_out[[0]]
            
            loss_i: mut[f16] = margin + d_ap - d_an
            if loss_i < zero:
                loss_i = zero
            total_loss = total_loss + loss_i
        
        avg_loss: f16 = total_loss / f16(dim0)
        z[[0]] = avg_loss

KERNEL = aikg_kernelbench_99_tripletmarginloss_custom