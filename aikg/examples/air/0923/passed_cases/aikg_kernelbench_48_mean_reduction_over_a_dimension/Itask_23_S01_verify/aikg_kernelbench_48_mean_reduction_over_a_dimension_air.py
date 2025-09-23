import numpy as np

from pyair.api import *

@air_kernel
def mean_reduction_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, dim2)
        z_queue = Queue(VECOUT, f32, 1, dim2)

        accum_tbuf = TBuf(f32, dim2)
        scalar_tbuf = TBuf(f32, dim2)
        accum_vec = Get(accum_tbuf)
        scalar_vec = Get(scalar_tbuf)

        for b in range(batch):
            Duplicate(accum_vec, 0.0, dim2)
            for i in range(dim1):
                offset = b * dim1 * dim2 + i * dim2
                x_tile = load_input(x_queue, x, offset, dim2, f32)
                Add(accum_vec, accum_vec, x_tile, dim2)
                FreeTensor(x_queue, x_tile)

            z_tile = AllocTensor(z_queue)
            Duplicate(scalar_vec, f32(dim1), dim2)
            Div(z_tile, accum_vec, scalar_vec, dim2)
            output_offset = b * dim2
            store_output(z_queue, z, output_offset, z_tile, dim2, f32)

KERNEL = mean_reduction_custom