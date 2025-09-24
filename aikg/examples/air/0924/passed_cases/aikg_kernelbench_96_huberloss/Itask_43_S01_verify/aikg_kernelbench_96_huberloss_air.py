import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_96_huberloss_custom(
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
        total_elements: i32 = batch * dim
        num_tiles: i32 = (total_elements + tile_size - 1) // tile_size
        total_loss: mut[f16] = f16(0.0)

        pred_que = Queue(VECIN, f16, 1, tile_size)
        target_que = Queue(VECIN, f16, 1, tile_size)

        diff_tbuf = TBuf(f16, tile_size)
        abs_diff_tbuf = TBuf(f16, tile_size)
        mask_tbuf = TBuf(u8, tile_size)
        true_branch_tbuf = TBuf(f16, tile_size)
        false_branch_tbuf = TBuf(f16, tile_size)
        loss_tbuf = TBuf(f16, tile_size)
        sum_dst_tbuf = TBuf(f16, 16)
        workspace_tbuf = TBuf(f16, tile_size)
        beta_tile_tbuf = TBuf(f16, tile_size)
        scale_tile_tbuf = TBuf(f16, tile_size)
        false_shift_tile_tbuf = TBuf(f16, tile_size)

        diff_tile = Get(diff_tbuf)
        abs_diff_tile = Get(abs_diff_tbuf)
        mask_tile = Get(mask_tbuf)
        true_branch_tile = Get(true_branch_tbuf)
        false_branch_tile = Get(false_branch_tbuf)
        loss_tile = Get(loss_tbuf)
        sum_dst = Get(sum_dst_tbuf)
        workspace = Get(workspace_tbuf)
        beta_tile = Get(beta_tile_tbuf)
        scale_tile = Get(scale_tile_tbuf)
        false_shift_tile = Get(false_shift_tile_tbuf)

        beta_val: f16 = f16(1.0)
        half_val: f16 = f16(0.5)
        scale_val: f16 = half_val / beta_val
        false_shift_val: f16 = half_val * beta_val

        for tile_idx in range(num_tiles):
            offset: i32 = tile_idx * tile_size
            actual_tile_size: i32 = tile_size
            if offset + tile_size > total_elements:
                actual_tile_size = total_elements - offset

            pred_tile = load_input(pred_que, predictions, offset, actual_tile_size, f16)
            target_tile = load_input(target_que, targets, offset, actual_tile_size, f16)

            Sub(diff_tile, pred_tile, target_tile, actual_tile_size)
            Abs(abs_diff_tile, diff_tile, actual_tile_size)

            Duplicate(beta_tile, beta_val, actual_tile_size)
            Compare(mask_tile, abs_diff_tile, beta_tile, "Enum::LT", actual_tile_size)

            Mul(true_branch_tile, diff_tile, diff_tile, actual_tile_size)
            Duplicate(scale_tile, scale_val, actual_tile_size)
            Mul(true_branch_tile, true_branch_tile, scale_tile, actual_tile_size)

            Duplicate(false_shift_tile, false_shift_val, actual_tile_size)
            Sub(false_branch_tile, abs_diff_tile, false_shift_tile, actual_tile_size)

            Select(loss_tile, mask_tile, true_branch_tile, false_branch_tile, "Enum::SEL_MODE_0", actual_tile_size)

            ReduceSum(sum_dst, loss_tile, workspace, actual_tile_size)
            tile_sum: f16 = sum_dst[[0]]
            total_loss = total_loss + tile_sum

            FreeTensor(pred_que, pred_tile)
            FreeTensor(target_que, target_tile)

        avg_loss: f16 = total_loss / f16(total_elements)
        z[[0]] = avg_loss


KERNEL = aikg_kernelbench_96_huberloss_custom