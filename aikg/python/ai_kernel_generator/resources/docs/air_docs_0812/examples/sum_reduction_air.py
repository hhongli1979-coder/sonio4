from pyair.api import *


@air_kernel
def sum_reduction_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, dim2)
        z_queue = Queue(VECOUT, f32, 1, dim2)

        scalar_tbuf = TBuf(f32, dim2)
        scalar_vec = Get(scalar_tbuf)

        for batch_idx in range(batch):
            z_tile = AllocTensor(z_queue)
            Duplicate(scalar_vec, 0.0, dim2)
            DataCopy(z_tile, scalar_vec, dim2)
            for row in range(dim1):
                offset = batch_idx * (dim1 * dim2) + row * dim2
                x_tile = load_input(x_queue, x, offset, dim2, f32)
                Add(z_tile, z_tile, x_tile, dim2)
                FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, batch_idx * dim2, z_tile, dim2, f32)


KERNEL = sum_reduction_custom
