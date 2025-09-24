import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_93_masked_cumsum_custom(
    x: GlobalTensor[f32],
    mask: GlobalTensor[i16],
    batch: i32,
    dim1: i32,
    z: GlobalTensor[f32],
):
    tile_len = 128
    num_tiles = dim1 // tile_len  # dim1=2048, so num_tiles=16
    block_idx = GetBlockIdx()
    used_cores: i32 = 16  # Use 16 cores

    if block_idx < used_cores:
        pipe = Pipe()  # Required initialization
        batch_per_core = batch // used_cores  # batch=128, so 8 per core
        start_batch = block_idx * batch_per_core

        # Declare Queues
        x_queue = Queue(VECIN, f32, 1, tile_len)
        mask_queue = Queue(VECIN, i16, 1, tile_len)
        z_queue = Queue(VECOUT, f32, 1, tile_len)

        # Declare TBufs for intermediate computations
        mask_f32_tbuf = TBuf(f32, tile_len)  # For mask conversion to f32
        masked_x_tbuf = TBuf(f32, tile_len)   # For masked input
        cumsum_local_tbuf = TBuf(f32, tile_len) # For cumulative sum output
        last_row_local_tbuf = TBuf(f32, tile_len) # For CumSum lastRow
        scalar_vec_tbuf = TBuf(f32, tile_len)  # For broadcasting scalars

        # Get LocalTensors from TBufs
        mask_f32 = Get(mask_f32_tbuf)
        masked_x = Get(masked_x_tbuf)
        cumsum_local = Get(cumsum_local_tbuf)
        last_row_local = Get(last_row_local_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)

        # Loop over batch elements assigned to this core
        for local_batch in range(batch_per_core):
            batch_idx = start_batch + local_batch
            running_sum: mut[f32] = 0.0  # Running sum for cumulative operation

            # Loop over tiles along dim1
            for j in range(num_tiles):
                offset = batch_idx * dim1 + j * tile_len

                # Load input tiles
                x_tile = load_input(x_queue, x, offset, tile_len, f32)
                mask_tile = load_input(mask_queue, mask, offset, tile_len, i16)

                # Convert mask to f32
                Cast(mask_f32, mask_tile, "Enum::RoundMode::CAST_NONE", tile_len)

                # Compute masked input: x * mask
                Mul(masked_x, x_tile, mask_f32, tile_len)

                # Compute cumulative sum within the tile
                CumSum(cumsum_local, last_row_local, masked_x, (1, tile_len))  # Workspace as size

                # Add running sum to the cumulative sum
                z_alloc = AllocTensor(z_queue)
                Duplicate(scalar_vec, running_sum, tile_len)  # Broadcast running_sum
                Add(z_alloc, cumsum_local, scalar_vec, tile_len)  # z_alloc = cumsum_local + running_sum

                # Store output tile
                store_output(z_queue, z, offset, z_alloc, tile_len, f32)

                # Update running sum with the last element of the current tile
                last_val = cumsum_local[[tile_len - 1]]
                running_sum = running_sum + last_val

                # Free input tiles to release memory
                FreeTensor(x_queue, x_tile)
                FreeTensor(mask_queue, mask_tile)


KERNEL = aikg_kernelbench_93_masked_cumsum_custom