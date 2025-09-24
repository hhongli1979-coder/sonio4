import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_40_layernorm_custom(
    x: GlobalTensor[f32], batch: i32, features: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]
):
    per_batch_size: i32 = features * dim1 * dim2
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = batch
    TILE_LENGTH: i32 = 128
    num_tiles: i32 = per_batch_size // TILE_LENGTH
    eps: f32 = 1e-5

    if blockIdx < USED_CORES:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, TILE_LENGTH)
        z_queue = Queue(VECOUT, f32, 1, TILE_LENGTH)

        tile_buf = TBuf(f32, TILE_LENGTH)
        mean_vec_buf = TBuf(f32, TILE_LENGTH)
        diff_buf = TBuf(f32, TILE_LENGTH)
        sq_buf = TBuf(f32, TILE_LENGTH)
        workspace_buf = TBuf(f32, 16)
        sum_tile_buf = TBuf(f32, 16)

        tile_tensor = Get(tile_buf)
        mean_vec = Get(mean_vec_buf)
        diff_tensor = Get(diff_buf)
        sq_tensor = Get(sq_buf)
        workspace = Get(workspace_buf)
        sum_tile = Get(sum_tile_buf)

        batch_index: i32 = blockIdx
        base_offset: i32 = batch_index * per_batch_size

        sum_total: f32 = 0.0
        for i in range(num_tiles):
            offset: i32 = base_offset + i * TILE_LENGTH
            x_tile = load_input(x_queue, x, offset, TILE_LENGTH, f32)
            ReduceSum(sum_tile, x_tile, workspace, TILE_LENGTH)
            tile_sum_val: f32 = sum_tile[[0]]
            sum_total = sum_total + tile_sum_val
            FreeTensor(x_queue, x_tile)

        mean_val: f32 = sum_total / f32(per_batch_size)

        var_sum_total: f32 = 0.0
        for i in range(num_tiles):
            offset: i32 = base_offset + i * TILE_LENGTH
            x_tile = load_input(x_queue, x, offset, TILE_LENGTH, f32)
            Duplicate(mean_vec, mean_val, TILE_LENGTH)
            Sub(diff_tensor, x_tile, mean_vec, TILE_LENGTH)
            Mul(sq_tensor, diff_tensor, diff_tensor, TILE_LENGTH)
            ReduceSum(sum_tile, sq_tensor, workspace, TILE_LENGTH)
            sq_sum_val: f32 = sum_tile[[0]]
            var_sum_total = var_sum_total + sq_sum_val
            FreeTensor(x_queue, x_tile)

        var_val: f32 = var_sum_total / f32(per_batch_size)
        std_val: f32 = sqrt(var_val + eps)

        for i in range(num_tiles):
            offset: i32 = base_offset + i * TILE_LENGTH
            x_tile = load_input(x_queue, x, offset, TILE_LENGTH, f32)
            z_tile = AllocTensor(z_queue)
            Duplicate(mean_vec, mean_val, TILE_LENGTH)
            Sub(z_tile, x_tile, mean_vec, TILE_LENGTH)
            Duplicate(mean_vec, std_val, TILE_LENGTH)
            Div(z_tile, z_tile, mean_vec, TILE_LENGTH)
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, TILE_LENGTH, f32)


KERNEL = aikg_kernelbench_40_layernorm_custom