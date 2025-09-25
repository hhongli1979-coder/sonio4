from pyair.api import *


@air_kernel
def sum_reduction_custom(x: GlobalTensor[f32], z: GlobalTensor[f32]):
    batch: i32 = 1
    dim1: i32 = 1
    dim2: i32 = 128
    block_idx = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        for batch_idx in range(batch):
            z_tile = LocalTensor(VECOUT, z, dim2, batch_idx * dim2, dim2, 1)
            Duplicate(z_tile, 0.0, dim2)
            for row in range(dim1):
                x_tile = LocalTensor(VECIN, x, dim2, batch_idx * (dim1 * dim2) + row * dim2, dim2, 1)
                Add(z_tile, z_tile, x_tile, dim2)


KERNEL = sum_reduction_custom
