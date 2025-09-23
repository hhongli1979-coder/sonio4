from pyair.api import *


@air_kernel
def argmin_over_a_dimension_custom(
    x: GlobalTensor[f32],
    dim0: i32,
    dim1: i32,
    dim2: i32,
    z: GlobalTensor[u32],
):
    block_idx: i32 = GetBlockIdx()
    used_cores: i32 = dim0
    if block_idx < used_cores:
        pipe = Pipe()
        batch_offset: i32 = block_idx * dim1 * dim2
        x_queue = Queue(VECIN, f32, 1, dim2)
        z_queue = Queue(VECOUT, u32, 1, dim2)

        min_values_tbuf = TBuf(f32, dim2)
        min_indices_tbuf = TBuf(u32, dim2)

        min_values = Get(min_values_tbuf)
        min_indices = Get(min_indices_tbuf)

        for row in range(dim1):
            row_offset = batch_offset + row * dim2
            row_tile = load_input(x_queue, x, row_offset, dim2, f32)
            for col in range(dim2):
                value = row_tile[[col]]
                if row == 0:
                    min_values[[col]] = value
                    min_indices[[col]] = 0
                else:
                    if value < min_values[[col]]:
                        min_values[[col]] = value
                        min_indices[[col]] = row
            FreeTensor(x_queue, row_tile)

        z_alloc = AllocTensor(z_queue)
        DataCopy(z_alloc, min_indices, dim2)
        DataCopy(z[block_idx * dim2], z_alloc, dim2)
        EnQue(z_queue, z_alloc)
        z_local = DeQue(z_queue)
        FreeTensor(z_queue, z_local)


KERNEL = argmin_over_a_dimension_custom
