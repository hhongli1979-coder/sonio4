from pyair.api import *


@air_kernel
def masked_cumsum_custom(
        x: GlobalTensor[f32],
        mask: GlobalTensor[i16],
        dim0: i32,
        dim1: i32,
        z: GlobalTensor[f32],
):
    tile_len = 128
    num_tiles = dim1 // tile_len
    block_idx = GetBlockIdx()
    rows_per_core = 2
    used_cores: i32 = 16

    if block_idx < used_cores:
        pipe = Pipe()
        start_row = block_idx * rows_per_core
        x_queue = Queue(VECIN, f32, 1, tile_len)
        m_queue = Queue(VECIN, i16, 1, tile_len)
        z_queue = Queue(VECOUT, f32, 1, tile_len)

        x_tmp_tbuf = TBuf(f32, tile_len)
        mask_f32_tbuf = TBuf(f32, tile_len)
        masked_x_tbuf = TBuf(f32, tile_len)
        cumsum_local_tbuf = TBuf(f32, tile_len)
        last_row_local_tbuf = TBuf(f32, tile_len)
        scalar_vec_tbuf = TBuf(f32, tile_len)

        x_tmp = Get(x_tmp_tbuf)
        mask_f32 = Get(mask_f32_tbuf)
        masked_x = Get(masked_x_tbuf)
        cumsum_local = Get(cumsum_local_tbuf)
        last_row_local = Get(last_row_local_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)

        for local_row in range(rows_per_core):
            row_idx = start_row + local_row
            running_sum: mut[f32] = 0

            for j in range(num_tiles):
                offset = row_idx * dim1 + j * tile_len

                x_local = load_input(x_queue, x, offset, tile_len, f32)
                mask_local = load_input(m_queue, mask, offset, tile_len, i16)

                Duplicate(scalar_vec, 0.0, tile_len)
                Add(x_tmp, x_local, scalar_vec, tile_len)

                Cast(mask_f32, mask_local, "Enum::RoundMode::CAST_NONE", tile_len)

                Mul(masked_x, x_tmp, mask_f32, tile_len)

                CumSum(cumsum_local, last_row_local, masked_x, (1, tile_len))

                z_alloc = AllocTensor(z_queue)
                Duplicate(scalar_vec, running_sum, tile_len)
                Add(z_alloc, cumsum_local, scalar_vec, tile_len)
                store_output(z_queue, z, offset, z_alloc, tile_len, f32)

                running_sum = running_sum + cumsum_local[[tile_len - 1]]
                FreeTensor(x_queue, x_local)
                FreeTensor(m_queue, mask_local)


KERNEL = masked_cumsum_custom
