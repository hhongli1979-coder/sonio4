import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_24_logsoftmax_custom(
    x: GlobalTensor[f32],
    batch: i32,
    dim: i32,
    z: GlobalTensor[f32],
):
    TILE_SIZE: i32 = 128
    block_idx = GetBlockIdx()
    used_cores: i32 = batch
    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        z_queue = Queue(VECOUT, f32, 1, TILE_SIZE)
        num_tiles: i32 = dim // TILE_SIZE

        acc_max_tbuf = TBuf(f32, TILE_SIZE)
        tmp_tbuf = TBuf(f32, TILE_SIZE)
        acc_sum_tbuf = TBuf(f32, TILE_SIZE)
        workspace_tbuf = TBuf(f32, 16)
        max_val_tbuf = TBuf(f32, 16)
        sum_val_tbuf = TBuf(f32, 16)
        scalar_vec_tbuf = TBuf(f32, TILE_SIZE)
        scalar_in_tbuf = TBuf(f32, 1)
        scalar_out_tbuf = TBuf(f32, 1)

        acc_max = Get(acc_max_tbuf)
        tmp = Get(tmp_tbuf)
        acc_sum = Get(acc_sum_tbuf)
        workspace = Get(workspace_tbuf)
        max_val_vec = Get(max_val_tbuf)
        sum_val_vec = Get(sum_val_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        scalar_in = Get(scalar_in_tbuf)
        scalar_out = Get(scalar_out_tbuf)

        batch_idx: i32 = block_idx
        offset_base: i32 = batch_idx * dim

        Duplicate(scalar_vec, -3.4e38, TILE_SIZE)
        DataCopy(acc_max, scalar_vec, TILE_SIZE)

        for tile_idx in range(num_tiles):
            offset: i32 = offset_base + tile_idx * TILE_SIZE
            x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
            Max(acc_max, acc_max, x_tile, TILE_SIZE)
            FreeTensor(x_queue, x_tile)

        ReduceMax(max_val_vec, acc_max, workspace, TILE_SIZE)
        max_val: f32 = max_val_vec[[0]]

        Duplicate(scalar_vec, 0.0, TILE_SIZE)
        DataCopy(acc_sum, scalar_vec, TILE_SIZE)

        for tile_idx in range(num_tiles):
            offset: i32 = offset_base + tile_idx * TILE_SIZE
            x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
            Duplicate(scalar_vec, max_val, TILE_SIZE)
            Sub(tmp, x_tile, scalar_vec, TILE_SIZE)
            Exp(tmp, tmp, TILE_SIZE)
            Add(acc_sum, acc_sum, tmp, TILE_SIZE)
            FreeTensor(x_queue, x_tile)

        ReduceSum(sum_val_vec, acc_sum, workspace, TILE_SIZE)
        sum_exp: f32 = sum_val_vec[[0]]

        scalar_in[[0]] = sum_exp
        Ln(scalar_out, scalar_in, 1)
        log_sum: f32 = scalar_out[[0]]

        for tile_idx in range(num_tiles):
            offset: i32 = offset_base + tile_idx * TILE_SIZE
            x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
            z_tile = AllocTensor(z_queue)
            Duplicate(scalar_vec, max_val, TILE_SIZE)
            Sub(tmp, x_tile, scalar_vec, TILE_SIZE)
            Duplicate(scalar_vec, log_sum, TILE_SIZE)
            Sub(z_tile, tmp, scalar_vec, TILE_SIZE)
            store_output(z_queue, z, offset, z_tile, TILE_SIZE, f32)
            FreeTensor(x_queue, x_tile)


KERNEL = aikg_kernelbench_24_logsoftmax_custom