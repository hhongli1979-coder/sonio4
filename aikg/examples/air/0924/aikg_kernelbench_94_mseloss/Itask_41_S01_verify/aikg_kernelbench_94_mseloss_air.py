import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_94_mseloss_custom(
    predictions: GlobalTensor[f16],
    targets: GlobalTensor[f16],
    batch: i32,
    dim: i32,
    z: GlobalTensor[f16],
):
    tile_size: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1

    if block_idx < used_cores:
        pipe = Pipe()
        
        pred_queue = Queue(VECIN, f16, 1, tile_size)
        target_queue = Queue(VECIN, f16, 1, tile_size)
        
        pred_f32_tbuf = TBuf(f32, tile_size)
        target_f32_tbuf = TBuf(f32, tile_size)
        diff_tbuf = TBuf(f32, tile_size)
        squared_tbuf = TBuf(f32, tile_size)
        sum_tbuf = TBuf(f32, 16)
        workspace_tbuf = TBuf(f32, 16)
        
        pred_f32_tile = Get(pred_f32_tbuf)
        target_f32_tile = Get(target_f32_tbuf)
        diff_tile = Get(diff_tbuf)
        squared_tile = Get(squared_tbuf)
        sum_tensor = Get(sum_tbuf)
        workspace = Get(workspace_tbuf)
        
        total_sum: mut[f32] = 0.0
        total_elements: i32 = batch * dim
        num_tiles: i32 = total_elements // tile_size
        
        for tile_idx in range(num_tiles):
            offset: i32 = tile_idx * tile_size
            
            pred_tile_f16 = load_input(pred_queue, predictions, offset, tile_size, f16)
            target_tile_f16 = load_input(target_queue, targets, offset, tile_size, f16)
            
            Cast(pred_f32_tile, pred_tile_f16, "Enum::RoundMode::CAST_NONE", tile_size)
            Cast(target_f32_tile, target_tile_f16, "Enum::RoundMode::CAST_NONE", tile_size)
            
            Sub(diff_tile, pred_f32_tile, target_f32_tile, tile_size)
            Mul(squared_tile, diff_tile, diff_tile, tile_size)
            
            ReduceSum(sum_tensor, squared_tile, workspace, tile_size)
            tile_sum: f32 = sum_tensor[[0]]
            total_sum = total_sum + tile_sum
            
            FreeTensor(pred_queue, pred_tile_f16)
            FreeTensor(target_queue, target_tile_f16)
        
        mean_val: f32 = total_sum / f32(total_elements)
        mean_f16: f16 = f16(mean_val)
        z[[0]] = mean_f16


KERNEL = aikg_kernelbench_94_mseloss_custom