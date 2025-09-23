import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_23_softmax_custom(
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

        acc_tbuf = TBuf(f32, TILE_SIZE)
        tmp_tbuf = TBuf(f32, TILE_SIZE)
        sum_acc_tbuf = TBuf(f32, TILE_SIZE)
        max_val_vec_tbuf = TBuf(f32, 16)
        sum_val_vec_tbuf = TBuf(f32, 16)
        workspace_tbuf = TBuf(f32, 16)
        scalar_vec_tbuf = TBuf(f32, TILE_SIZE)

        acc = Get(acc_tbuf)
        tmp = Get(tmp_tbuf)
        sum_acc = Get(sum_acc_tbuf)
        max_val_vec = Get(max_val_vec_tbuf)
        sum_val_vec = Get(sum_val_vec_tbuf)
        workspace = Get(workspace_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)

        batch_idx: i32 = block_idx
        row_offset: i32 = batch_idx * dim

        # Step 1: Compute max value
        Duplicate(scalar_vec, -3.4e38, TILE_SIZE)
        DataCopy(acc, scalar_vec, TILE_SIZE)

        for tile_idx in range(num_tiles):
            offset: i32 = row_offset + tile_idx * TILE_SIZE
            x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
            Max(acc, acc, x_tile, TILE_SIZE)
            FreeTensor(x_queue, x_tile)

        ReduceMax(max_val_vec, acc, workspace, TILE_SIZE)
        max_val: f32 = max_val_vec[[0]]

        # Step 2: Compute sum of exp
        Duplicate(scalar_vec, 0.0, TILE_SIZE)
        DataCopy(sum_acc, scalar_vec, TILE_SIZE)

        for tile_idx in range(num_tiles):
            offset: i32 = row_offset + tile_idx * TILE_SIZE
            x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
            Duplicate(scalar_vec, max_val, TILE_SIZE)
            Sub(tmp, x_tile, scalar_vec, TILE_SIZE)
            Exp(tmp, tmp, TILE_SIZE)
            Add(sum_acc, sum_acc, tmp, TILE_SIZE)
            FreeTensor(x_queue, x_tile)

        ReduceSum(sum_val_vec, sum_acc, workspace, TILE_SIZE)
        exp_sum: f32 = sum_val_vec[[0]]

        # Step 3: Compute softmax output
        for tile_idx in range(num_tiles):
            offset: i32 = row_offset + tile_idx * TILE_SIZE
            x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
            z_tile = AllocTensor(z_queue)
            Duplicate(scalar_vec, max_val, TILE_SIZE)
            Sub(z_tile, x_tile, scalar_vec, TILE_SIZE)
            Exp(z_tile, z_tile, TILE_SIZE)
            Duplicate(scalar_vec, exp_sum, TILE_SIZE)
            Div(z_tile, z_tile, scalar_vec, TILE_SIZE)
            store_output(z_queue, z, offset, z_tile, TILE_SIZE, f32)
            FreeTensor(x_queue, x_tile)

KERNEL = aikg_kernelbench_23_softmax_custom