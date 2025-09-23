import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_97_cosinesimilarityloss_custom(
    predictions: GlobalTensor[f32],
    targets: GlobalTensor[f32],
    batch: i32,
    dim: i32,
    z: GlobalTensor[f32],
):
    tile_size: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1

    if block_idx < used_cores:
        pipe = Pipe()
        total_loss: mut[f32] = 0.0

        pred_que = Queue(VECIN, f32, 1, tile_size)
        targ_que = Queue(VECIN, f32, 1, tile_size)

        pred_tile_tbuf = TBuf(f32, tile_size)
        targ_tile_tbuf = TBuf(f32, tile_size)
        temp_tile_tbuf = TBuf(f32, tile_size)
        sum_tbuf = TBuf(f32, 16)
        workspace_tbuf = TBuf(f32, 16)

        pred_tile = Get(pred_tile_tbuf)
        targ_tile = Get(targ_tile_tbuf)
        temp_tile = Get(temp_tile_tbuf)
        sum_tensor = Get(sum_tbuf)
        workspace = Get(workspace_tbuf)

        for batch_idx in range(batch):
            dot_sum: mut[f32] = 0.0
            pred_sq_sum: mut[f32] = 0.0
            targ_sq_sum: mut[f32] = 0.0
            sample_offset = batch_idx * dim

            for tile_idx in range(dim // tile_size):
                tile_offset = sample_offset + tile_idx * tile_size

                pred_tile_val = load_input(pred_que, predictions, tile_offset, tile_size, f32)
                targ_tile_val = load_input(targ_que, targets, tile_offset, tile_size, f32)

                Mul(temp_tile, pred_tile_val, targ_tile_val, tile_size)
                ReduceSum(sum_tensor, temp_tile, workspace, tile_size)
                dot_partial: f32 = sum_tensor[[0]]
                dot_sum = dot_sum + dot_partial

                Mul(temp_tile, pred_tile_val, pred_tile_val, tile_size)
                ReduceSum(sum_tensor, temp_tile, workspace, tile_size)
                pred_sq_partial: f32 = sum_tensor[[0]]
                pred_sq_sum = pred_sq_sum + pred_sq_partial

                Mul(temp_tile, targ_tile_val, targ_tile_val, tile_size)
                ReduceSum(sum_tensor, temp_tile, workspace, tile_size)
                targ_sq_partial: f32 = sum_tensor[[0]]
                targ_sq_sum = targ_sq_sum + targ_sq_partial

                FreeTensor(pred_que, pred_tile_val)
                FreeTensor(targ_que, targ_tile_val)

            norm_p: f32 = sqrt(pred_sq_sum)
            norm_t: f32 = sqrt(targ_sq_sum)
            cosine_sim: f32 = dot_sum / (norm_p * norm_t)
            loss_val: f32 = 1.0 - cosine_sim
            total_loss = total_loss + loss_val

        avg_loss: f32 = total_loss / f32(batch)
        z[[0]] = avg_loss


KERNEL = aikg_kernelbench_97_cosinesimilarityloss_custom