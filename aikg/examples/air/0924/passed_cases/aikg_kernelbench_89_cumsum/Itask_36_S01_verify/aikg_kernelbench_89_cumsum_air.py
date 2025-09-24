import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_89_cumsum_custom(x: GlobalTensor[f32], batch: i32, dim1: i32, z: GlobalTensor[f32]):
    block_idx = GetBlockIdx()
    used_cores: i32 = min(batch, 16)

    if block_idx < used_cores:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, dim1)
        z_queue = Queue(VECOUT, f32, 1, dim1)
        
        last_row_tbuf = TBuf(f32, dim1)
        workspace_tbuf = TBuf(f32, dim1)
        
        last_row_local = Get(last_row_tbuf)
        workspace_local = Get(workspace_tbuf)
        
        batch_idx = block_idx
        if batch_idx < batch:
            offset = batch_idx * dim1
            x_tile = load_input(x_queue, x, offset, dim1, f32)
            
            z_alloc = AllocTensor(z_queue)
            
            Duplicate(last_row_local, 0.0, dim1)
            
            CumSum(z_alloc, last_row_local, x_tile, workspace_local)
            
            store_output(z_queue, z, offset, z_alloc, dim1, f32)
            
            FreeTensor(x_queue, x_tile)

KERNEL = aikg_kernelbench_89_cumsum_custom