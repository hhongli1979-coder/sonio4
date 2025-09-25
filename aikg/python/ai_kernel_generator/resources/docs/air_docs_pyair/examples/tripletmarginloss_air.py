from pyair.api import *


@air_kernel
def tripletmarginloss_custom(
    anchor: GlobalTensor[f32],
    positive: GlobalTensor[f32],
    negative: GlobalTensor[f32],
    z: GlobalTensor[f32],
):
    dim0: i32 = 2
    dim1: i32 = 4096
    tile_size: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1

    if block_idx < used_cores:
        total_loss: mut[f32] = 0.0
        diff_pos_sq_tile = LocalTensor(VECCALC, f32, tile_size)
        diff_pos_tile = LocalTensor(VECCALC, f32, tile_size)
        diff_neg_sq_tile = LocalTensor(VECCALC, f32, tile_size)
        diff_neg_tile = LocalTensor(VECCALC, f32, tile_size)
        sum_tensor = LocalTensor(VECCALC, f32, 8)
        workspace = LocalTensor(VECCALC, f32, 8)

        for batch_idx in range(dim0):
            d_pos_sq: mut[f32] = 0.0
            d_neg_sq: mut[f32] = 0.0
            batch_offset = batch_idx * dim1

            for tile_idx in range(dim1 // tile_size):
                tile_offset = batch_offset + tile_idx * tile_size
                anchor_tile = LocalTensor(VECIN, anchor, tile_size, tile_offset, tile_size, 1)
                positive_tile = LocalTensor(VECIN, positive, tile_size, tile_offset, tile_size, 1)
                negative_tile = LocalTensor(VECIN, negative, tile_size, tile_offset, tile_size, 1)

                Sub(diff_pos_tile, anchor_tile, positive_tile, tile_size)
                Mul(diff_pos_sq_tile, diff_pos_tile, diff_pos_tile, tile_size)
                ReduceSum(sum_tensor, diff_pos_sq_tile, workspace, tile_size)
                pos_sum_val: f32 = sum_tensor[[0]]
                d_pos_sq = d_pos_sq + pos_sum_val

                Sub(diff_neg_tile, anchor_tile, negative_tile, tile_size)
                Mul(diff_neg_sq_tile, diff_neg_tile, diff_neg_tile, tile_size)
                ReduceSum(sum_tensor, diff_neg_sq_tile, workspace, tile_size)
                neg_sum_val: f32 = sum_tensor[[0]]
                d_neg_sq = d_neg_sq + neg_sum_val

            d_pos: f32 = sqrt(d_pos_sq)
            d_neg: f32 = sqrt(d_neg_sq)

            margin: f32 = 1.0
            zero: f32 = 0.0
            loss_val: mut[f32] = margin + d_pos - d_neg
            if loss_val < zero:
                loss_val = zero

            total_loss = total_loss + loss_val

        avg_loss: f32 = total_loss / dim0
        z[[0]] = avg_loss


KERNEL = tripletmarginloss_custom
