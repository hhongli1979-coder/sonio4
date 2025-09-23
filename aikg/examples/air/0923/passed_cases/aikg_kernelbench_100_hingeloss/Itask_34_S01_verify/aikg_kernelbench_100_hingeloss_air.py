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
    tile_size: i32 = 128
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 1

    if block_idx < used_cores:
        pipe = Pipe()
        total_sum: mut[f32] = 0.0
        total_elements: i32 = dim0 * dim1

        pred_que = Queue(VECIN, f32, 1, tile_size)
        target_que = Queue(VECIN, f32, 1, tile_size)

        product_tbuf = TBuf(f32, tile_size)
        loss_tbuf = TBuf(f32, tile_size)
        clipped_tbuf = TBuf(f32, tile_size)
        ones_tbuf = TBuf(f32, tile_size)
        sum_tbuf = TBuf(f32, 16)
        workspace_tbuf = TBuf(f32, 16)

        product_tile = Get(product_tbuf)
        loss_tile = Get(loss_tbuf)
        clipped_tile = Get(clipped_tbuf)
        ones_tile = Get(ones_tbuf)
        sum_tensor = Get(sum_tbuf)
        workspace = Get(workspace_tbuf)

        Duplicate(ones_tile, 1.0, tile_size)

        num_tiles: i32 = total_elements // tile_size
        for tile_idx in range(num_tiles):
            offset: i32 = tile_idx * tile_size
            pred_tile = load_input(pred_que, predictions, offset, tile_size, f32)
            target_tile = load_input(target_que, targets, offset, tile_size, f32)

            Mul(product_tile, pred_tile, target_tile, tile_size)
            Sub(loss_tile, ones_tile, product_tile, tile_size)
            Relu(clipped_tile, loss_tile, tile_size)
            ReduceSum(sum_tensor, clipped_tile, workspace, tile_size)
            tile_sum: f32 = sum_tensor[[0]]
            total_sum = total_sum + tile_sum

            FreeTensor(pred_que, pred_tile)
            FreeTensor(target_que, target_tile)

        mean_loss: f32 = total_sum / total_elements
        z[[0]] = mean_loss


KERNEL = aikg_kernelbench_100_hingeloss_custom