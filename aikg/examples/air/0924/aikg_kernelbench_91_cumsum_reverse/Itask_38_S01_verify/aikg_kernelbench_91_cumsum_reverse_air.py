import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_91_cumsum_reverse_custom(
        x: GlobalTensor[f32],
        batch: i32,
        dim1: i32,
        z: GlobalTensor[f32],
):
    tile_len: i32 = 128
    num_tiles: i32 = dim1 // tile_len
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = 16
    batch_per_core: i32 = batch // used_cores

    if block_idx < used_cores:
        pipe = Pipe()
        start_batch: i32 = block_idx * batch_per_core
        x_queue = Queue(VECIN, f32, 1, tile_len)
        z_queue = Queue(VECOUT, f32, 1, tile_len)

        flipped_tbuf = TBuf(f32, tile_len)
        cum_dst_tbuf = TBuf(f32, tile_len)
        last_row_tbuf = TBuf(f32, tile_len)
        workspace_cum_tbuf = TBuf(f32, tile_len)
        rev_cum_tbuf = TBuf(f32, tile_len)
        scalar_vec_tbuf = TBuf(f32, tile_len)
        sum_dst_tbuf = TBuf(f32, 1)
        work_sum_tbuf = TBuf(f32, tile_len)

        flipped_tile = Get(flipped_tbuf)
        cum_dst = Get(cum_dst_tbuf)
        last_row = Get(last_row_tbuf)
        workspace_cum = Get(workspace_cum_tbuf)
        rev_cum = Get(rev_cum_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        sum_dst = Get(sum_dst_tbuf)
        work_sum = Get(work_sum_tbuf)

        for local_b in range(batch_per_core):
            b: i32 = start_batch + local_b
            running_sum: f32 = 0.0
            for i in range(num_tiles):
                j: i32 = num_tiles - 1 - i
                offset: i32 = b * dim1 + j * tile_len
                x_tile = load_input(x_queue, x, offset, tile_len, f32)

                for k in range(tile_len):
                    flipped_tile[[k]] = x_tile[[tile_len - 1 - k]]

                CumSum(cum_dst, last_row, flipped_tile, workspace_cum)

                for k in range(tile_len):
                    rev_cum[[k]] = cum_dst[[tile_len - 1 - k]]

                z_tile = AllocTensor(z_queue)
                Duplicate(scalar_vec, running_sum, tile_len)
                Add(z_tile, rev_cum, scalar_vec, tile_len)
                store_output(z_queue, z, offset, z_tile, tile_len, f32)

                ReduceSum(sum_dst, x_tile, work_sum, tile_len)
                running_sum = running_sum + sum_dst[[0]]
                FreeTensor(x_queue, x_tile)


KERNEL = aikg_kernelbench_91_cumsum_reverse_custom
