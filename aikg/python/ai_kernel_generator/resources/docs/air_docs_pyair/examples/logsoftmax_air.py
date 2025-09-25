from pyair.api import *


@air_kernel
def logsoftmax_custom(
    x: GlobalTensor[f32],
    z: GlobalTensor[f32],
):
    dim0: i32 = 4
    dim1: i32 = 16384
    TILE_SIZE: i32 = 128
    block_idx = GetBlockIdx()
    used_cores: i32 = 4
    if block_idx < used_cores:
        num_tiles = dim1 // TILE_SIZE

        acc = LocalTensor(VECCALC, f32, TILE_SIZE)
        tmp = LocalTensor(VECCALC, f32, TILE_SIZE)
        sum_acc = LocalTensor(VECCALC, f32, TILE_SIZE)
        max_val_vec = LocalTensor(VECCALC, f32, 8)
        workspace = LocalTensor(VECCALC, f32, 8)
        sum_val_vec = LocalTensor(VECCALC, f32, 8)
        exp_sum_vec = LocalTensor(VECCALC, f32, 1)
        log_sum_vec = LocalTensor(VECCALC, f32, 1)
        scalar_vec = LocalTensor(VECCALC, f32, TILE_SIZE)

        for batch in range(dim0):
            row_offset = batch * dim1

            Duplicate(acc, -3.4e38, TILE_SIZE)
            for tile_idx in range(num_tiles):
                offset = row_offset + tile_idx * TILE_SIZE
                x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1)
                Max(acc, acc, x_tile, TILE_SIZE)
            ReduceMax(max_val_vec, acc, workspace, TILE_SIZE)
            max_val = max_val_vec[[0]]

            Duplicate(sum_acc, 0.0, TILE_SIZE)
            for tile_idx in range(num_tiles):
                offset = row_offset + tile_idx * TILE_SIZE
                x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1)
                Duplicate(scalar_vec, max_val, TILE_SIZE)
                Sub(tmp, x_tile, scalar_vec, TILE_SIZE)
                Exp(tmp, tmp, TILE_SIZE)
                Add(sum_acc, sum_acc, tmp, TILE_SIZE)
            ReduceSum(sum_val_vec, sum_acc, workspace, TILE_SIZE)
            exp_sum = sum_val_vec[[0]]

            exp_sum_vec[[0]] = exp_sum
            Ln(log_sum_vec, exp_sum_vec, 1)
            log_sum = log_sum_vec[[0]]

            for tile_idx in range(num_tiles):
                offset = row_offset + tile_idx * TILE_SIZE
                x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset, TILE_SIZE, 1)
                Duplicate(scalar_vec, max_val, TILE_SIZE)
                Sub(tmp, x_tile, scalar_vec, TILE_SIZE)
                z_tile = LocalTensor(VECOUT, z, TILE_SIZE, offset, TILE_SIZE, 1)
                Duplicate(scalar_vec, log_sum, TILE_SIZE)
                Sub(z_tile, tmp, scalar_vec, TILE_SIZE)


KERNEL = logsoftmax_custom
