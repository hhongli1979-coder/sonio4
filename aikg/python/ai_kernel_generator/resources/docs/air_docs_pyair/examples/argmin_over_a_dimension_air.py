from pyair.api import *


@air_kernel
def argmin_over_a_dimension_custom(
    x: GlobalTensor[f32],
    z: GlobalTensor[u32],
):
    dim0: i32 = 2
    dim1: i32 = 128
    dim2: i32 = 256
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = dim0
    if block_idx < used_cores:
        batch_offset: i32 = block_idx * dim1 * dim2

        min_values = LocalTensor(VECCALC, f32, dim2)
        min_indices = LocalTensor(VECOUT, z, dim2, block_idx * dim2, dim2, 1)

        for row in range(dim1):
            row_offset = batch_offset + row * dim2
            row_tile = LocalTensor(VECIN, x, dim2, row_offset, dim2, 1)
            for col in range(dim2):
                value = row_tile[[col]]
                if row == 0:
                    min_values[[col]] = value
                    min_indices[[col]] = 0
                else:
                    if value < min_values[[col]]:
                        min_values[[col]] = value
                        min_indices[[col]] = row



KERNEL = argmin_over_a_dimension_custom
