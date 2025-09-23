from pyair.api import *


@air_kernel
def logsoftmax_custom(
    x: GlobalTensor[f32],
    dim0: i32,
    dim1: i32,
    z: GlobalTensor[f32],
):
    TILE_SIZE: i32 = 128
    block_idx = GetBlockIdx()
    used_cores: i32 = 4
    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, TILE_SIZE)
        z_queue = Queue(VECOUT, f32, 1, TILE_SIZE)
        num_tiles = dim1 // TILE_SIZE

        acc_tbuf = TBuf(f32, TILE_SIZE)
        tmp_tbuf = TBuf(f32, TILE_SIZE)
        sum_acc_tbuf = TBuf(f32, TILE_SIZE)
        max_val_tbuf = TBuf(f32, 16)
        workspace_tbuf = TBuf(f32, 16)
        sum_val_tbuf = TBuf(f32, 16)
        exp_sum_vec_tbuf = TBuf(f32, 1)
        log_sum_vec_tbuf = TBuf(f32, 1)
        scalar_vec_tbuf = TBuf(f32, TILE_SIZE)

        acc = Get(acc_tbuf)
        tmp = Get(tmp_tbuf)
        sum_acc = Get(sum_acc_tbuf)
        max_val_vec = Get(max_val_tbuf)
        workspace = Get(workspace_tbuf)
        sum_val_vec = Get(sum_val_tbuf)
        exp_sum_vec = Get(exp_sum_vec_tbuf)
        log_sum_vec = Get(log_sum_vec_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)

        for batch in range(dim0):
            row_offset = batch * dim1

            Duplicate(scalar_vec, -3.4e38, TILE_SIZE)
            DataCopy(acc, scalar_vec, TILE_SIZE)

            for tile_idx in range(num_tiles):
                offset = row_offset + tile_idx * TILE_SIZE
                x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
                Max(acc, acc, x_tile, TILE_SIZE)
                FreeTensor(x_queue, x_tile)
            ReduceMax(max_val_vec, acc, workspace, TILE_SIZE)
            max_val = max_val_vec[[0]]

            Duplicate(scalar_vec, 0.0, TILE_SIZE)
            DataCopy(sum_acc, scalar_vec, TILE_SIZE)
            for tile_idx in range(num_tiles):
                offset = row_offset + tile_idx * TILE_SIZE
                x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
                Duplicate(scalar_vec, max_val, TILE_SIZE)
                Sub(tmp, x_tile, scalar_vec, TILE_SIZE)
                Exp(tmp, tmp, TILE_SIZE)
                Add(sum_acc, sum_acc, tmp, TILE_SIZE)
                FreeTensor(x_queue, x_tile)
            ReduceSum(sum_val_vec, sum_acc, workspace, TILE_SIZE)
            exp_sum = sum_val_vec[[0]]

            exp_sum_vec[[0]] = exp_sum
            Ln(log_sum_vec, exp_sum_vec, 1)
            log_sum = log_sum_vec[[0]]

            for tile_idx in range(num_tiles):
                offset = row_offset + tile_idx * TILE_SIZE
                x_tile = load_input(x_queue, x, offset, TILE_SIZE, f32)
                Duplicate(scalar_vec, max_val, TILE_SIZE)
                Sub(tmp, x_tile, scalar_vec, TILE_SIZE)
                FreeTensor(x_queue, x_tile)
                z_tile = AllocTensor(z_queue)
                Duplicate(scalar_vec, log_sum, TILE_SIZE)
                Sub(z_tile, tmp, scalar_vec, TILE_SIZE)
                store_output(z_queue, z, offset, z_tile, TILE_SIZE, f32)


KERNEL = logsoftmax_custom
