from pyair.api import *


@air_kernel
def masked_cumsum_custom(
        x: GlobalTensor[f32],
        mask: GlobalTensor[i16],
        z: GlobalTensor[f32],
):
    dim0: i32 = 32
    dim1: i32 = 4096
    tile_len = 128
    num_tiles = dim1 // tile_len
    block_idx = GetBlockIdx()
    rows_per_core = 2
    used_cores: i32 = 16

    if block_idx < used_cores:
        start_row = block_idx * rows_per_core
        x_tmp = LocalTensor(VECCALC, f32, tile_len)
        mask_f32 = LocalTensor(VECCALC, f32, tile_len)
        masked_x = LocalTensor(VECCALC, f32, tile_len)
        cumsum_local = LocalTensor(VECCALC, f32, tile_len)
        last_row_local = LocalTensor(VECCALC, f32, tile_len)
        scalar_vec = LocalTensor(VECCALC, f32, tile_len)

        for local_row in range(rows_per_core):
            row_idx = start_row + local_row
            running_sum: mut[f32] = 0

            for j in range(num_tiles):
                offset = row_idx * dim1 + j * tile_len

                x_local = LocalTensor(VECIN, x, tile_len, offset, tile_len, 1)
                mask_local = LocalTensor(VECIN, mask, tile_len, offset, tile_len, 1)

                Duplicate(scalar_vec, 0.0, tile_len)
                Add(x_tmp, x_local, scalar_vec, tile_len)

                Cast(mask_f32, mask_local, "Enum::RoundMode::CAST_NONE", tile_len)

                Mul(masked_x, x_tmp, mask_f32, tile_len)

                CumSum(cumsum_local, last_row_local, masked_x, (1, tile_len))

                z_local = LocalTensor(VECOUT, z, tile_len, offset, tile_len, 1)

                Duplicate(scalar_vec, running_sum, tile_len)
                Add(z_local, cumsum_local, scalar_vec, tile_len)
                running_sum = running_sum + cumsum_local[[tile_len - 1]]


KERNEL = masked_cumsum_custom
