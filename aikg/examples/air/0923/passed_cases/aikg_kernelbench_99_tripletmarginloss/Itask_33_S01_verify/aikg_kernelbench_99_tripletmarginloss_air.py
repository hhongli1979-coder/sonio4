import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_99_tripletmarginloss_custom(
    anchor: GlobalTensor[f16],
    positive: GlobalTensor[f16],
    negative: GlobalTensor[f16],
    dim0: i32,
    dim1: i32,
    z: GlobalTensor[f16],
):
    tile_size: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1

    if block_idx < used_cores:
        pipe = Pipe()
        total_loss: mut[f32] = 0.0

        anchor_que = Queue(VECIN, f16, 1, tile_size)
        positive_que = Queue(VECIN, f16, 1, tile_size)
        negative_que = Queue(VECIN, f16, 1, tile_size)

        diff_pos_tile_tbuf = TBuf(f16, tile_size)
        diff_neg_tile_tbuf = TBuf(f16, tile_size)
        diff_pos_sq_tile_tbuf = TBuf(f16, tile_size)
        diff_neg_sq_tile_tbuf = TBuf(f16, tile_size)
        sum_tensor_tbuf = TBuf(f16, 16)
        workspace_tbuf = TBuf(f16, 16)

        diff_pos_tile = Get(diff_pos_tile_tbuf)
        diff_neg_tile = Get(diff_neg_tile_tbuf)
        diff_pos_sq_tile = Get(diff_pos_sq_tile_tbuf)
        diff_neg_sq_tile = Get(diff_neg_sq_tile_tbuf)
        sum_tensor = Get(sum_tensor_tbuf)
        workspace = Get(workspace_tbuf)

        for batch_idx in range(dim0):
            d_pos_sq: mut[f32] = 0.0
            d_neg_sq: mut[f32] = 0.0
            batch_offset: i32 = batch_idx * dim1

            for tile_idx in range(dim1 // tile_size):
                tile_offset: i32 = batch_offset + tile_idx * tile_size

                anchor_tile = load_input(anchor_que, anchor, tile_offset, tile_size, f16)
                positive_tile = load_input(positive_que, positive, tile_offset, tile_size, f16)
                negative_tile = load_input(negative_que, negative, tile_offset, tile_size, f16)

                Sub(diff_pos_tile, anchor_tile, positive_tile, tile_size)
                Mul(diff_pos_sq_tile, diff_pos_tile, diff_pos_tile, tile_size)
                ReduceSum(sum_tensor, diff_pos_sq_tile, workspace, tile_size)
                pos_sum_val: f16 = sum_tensor[[0]]
                d_pos_sq = d_pos_sq + f32(pos_sum_val)

                Sub(diff_neg_tile, anchor_tile, negative_tile, tile_size)
                Mul(diff_neg_sq_tile, diff_neg_tile, diff_neg_tile, tile_size)
                ReduceSum(sum_tensor, diff_neg_sq_tile, workspace, tile_size)
                neg_sum_val: f16 = sum_tensor[[0]]
                d_neg_sq = d_neg_sq + f32(neg_sum_val)

                FreeTensor(anchor_que, anchor_tile)
                FreeTensor(positive_que, positive_tile)
                FreeTensor(negative_que, negative_tile)

            d_pos: f32 = sqrt(d_pos_sq)
            d_neg: f32 = sqrt(d_neg_sq)

            margin: f32 = 1.0
            zero: f32 = 0.0
            loss_val: mut[f32] = margin + d_pos - d_neg
            if loss_val < zero:
                loss_val = zero

            total_loss = total_loss + loss_val

        avg_loss: f32 = total_loss / f32(dim0)
        z[[0]] = f16(avg_loss)


KERNEL = aikg_kernelbench_99_tripletmarginloss_custom