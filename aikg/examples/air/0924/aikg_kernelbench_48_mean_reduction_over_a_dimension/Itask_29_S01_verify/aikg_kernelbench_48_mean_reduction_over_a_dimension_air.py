import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_48_mean_reduction_over_a_dimension_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]):
    block_idx = GetBlockIdx()
    if block_idx < batch:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, dim2)
        z_queue = Queue(VECOUT, f32, 1, dim2)
        
        accum_tbuf = TBuf(f32, dim2)
        scalar_tbuf = TBuf(f32, dim2)
        accum_vec = Get(accum_tbuf)
        scalar_vec = Get(scalar_tbuf)
        
        b: i32 = block_idx
        
        Duplicate(scalar_vec, 0.0, dim2)
        DataCopy(accum_vec, scalar_vec, dim2)
        
        for i in range(dim1):
            offset = b * (dim1 * dim2) + i * dim2
            x_tile = load_input(x_queue, x, offset, dim2, f32)
            Add(accum_vec, accum_vec, x_tile, dim2)
            FreeTensor(x_queue, x_tile)
        
        dim1_f32: f32 = f32(dim1)
        Duplicate(scalar_vec, dim1_f32, dim2)
        Div(accum_vec, accum_vec, scalar_vec, dim2)
        
        z_tile = AllocTensor(z_queue)
        DataCopy(z_tile, accum_vec, dim2)
        offset_z = b * dim2
        store_output(z_queue, z, offset_z, z_tile, dim2, f32)


KERNEL = aikg_kernelbench_48_mean_reduction_over_a_dimension_custom