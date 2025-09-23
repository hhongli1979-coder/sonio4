import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_94_mseloss_custom(predictions: GlobalTensor[f16], targets: GlobalTensor[f16], batch_size: i32, input_size: i32, loss: GlobalTensor[f16]):
    block_idx = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        tile_size: i32 = 128
        N: i32 = batch_size * input_size
        num_tiles: i32 = N // tile_size

        pred_queue = Queue(VECIN, f16, 1, tile_size)
        target_queue = Queue(VECIN, f16, 1, tile_size)

        diff_tbuf = TBuf(f16, tile_size)
        squared_diff_tbuf = TBuf(f16, tile_size)
        work_tbuf = TBuf(f16, 16)
        sum_tbuf = TBuf(f16, 16)

        diff_tile = Get(diff_tbuf)
        squared_diff_tile = Get(squared_diff_tbuf)
        work_tensor = Get(work_tbuf)
        sum_tensor = Get(sum_tbuf)

        total_sum: f16 = f16(0.0)

        for i in range(num_tiles):
            offset = i * tile_size
            pred_tile = load_input(pred_queue, predictions, offset, tile_size, f16)
            target_tile = load_input(target_queue, targets, offset, tile_size, f16)

            Sub(diff_tile, pred_tile, target_tile, tile_size)
            Mul(squared_diff_tile, diff_tile, diff_tile, tile_size)
            ReduceSum(sum_tensor, squared_diff_tile, work_tensor, tile_size)
            tile_sum: f16 = sum_tensor[[0]]
            total_sum = total_sum + tile_sum

            FreeTensor(pred_queue, pred_tile)
            FreeTensor(target_queue, target_tile)

        mean_val: f16 = total_sum / f16(N)
        loss[[0]] = mean_val

KERNEL = aikg_kernelbench_94_mseloss_custom