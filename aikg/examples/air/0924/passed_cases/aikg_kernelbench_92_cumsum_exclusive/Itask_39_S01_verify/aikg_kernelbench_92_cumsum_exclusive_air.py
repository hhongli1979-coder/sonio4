import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_92_cumsum_exclusive_custom(
    x: GlobalTensor[f32],
    batch: i32,
    dim: i32,
    z: GlobalTensor[f32],
):
    tile_len = 128
    num_tiles = dim // tile_len
    block_idx = GetBlockIdx()
    used_cores: i32 = 16
    batches_per_core = batch // used_cores

    if block_idx < used_cores:
        pipe = Pipe()
        start_batch = block_idx * batches_per_core
        x_queue = Queue(VECIN, f32, 1, tile_len)
        z_queue = Queue(VECOUT, f32, 1, tile_len)

        x_buf = TBuf(f32, tile_len)
        cumsum_buf = TBuf(f32, tile_len)
        last_row_buf = TBuf(f32, tile_len)
        diff_buf = TBuf(f32, tile_len)
        scalar_buf = TBuf(f32, tile_len)

        x_local = Get(x_buf)
        cumsum_local = Get(cumsum_buf)
        last_row_local = Get(last_row_buf)
        diff_local = Get(diff_buf)
        scalar_vec = Get(scalar_buf)

        for local_batch in range(batches_per_core):
            batch_idx: i32 = start_batch + local_batch
            running_sum: mut[f32] = 0.0

            for tile_idx in range(num_tiles):
                offset: i32 = batch_idx * dim + tile_idx * tile_len

                x_tile = load_input(x_queue, x, offset, tile_len, f32)

                CumSum(cumsum_local, last_row_local, x_tile, (1, tile_len))

                Sub(diff_local, cumsum_local, x_tile, tile_len)

                Duplicate(scalar_vec, running_sum, tile_len)

                z_alloc = AllocTensor(z_queue)
                Add(z_alloc, scalar_vec, diff_local, tile_len)

                store_output(z_queue, z, offset, z_alloc, tile_len, f32)

                last_val: f32 = cumsum_local[[tile_len - 1]]
                running_sum = running_sum + last_val

                FreeTensor(x_queue, x_tile)

KERNEL = aikg_kernelbench_92_cumsum_exclusive_custom