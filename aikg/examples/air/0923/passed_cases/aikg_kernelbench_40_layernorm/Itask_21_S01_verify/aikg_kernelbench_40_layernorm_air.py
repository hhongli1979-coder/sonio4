import numpy as np

from pyair.api import *


@air_kernel
def aikg_kernelbench_40_layernorm_custom(
    x: GlobalTensor[f32], batch: i32, features: i32, dim1: i32, dim2: i32, z: GlobalTensor[f32]
):
    elements_per_batch: i32 = features * dim1 * dim2
    blockIdx: i32 = GetBlockIdx()
    eps: f32 = 0.00001  # 1e-5
    
    if blockIdx < batch:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, 128)
        z_queue = Queue(VECOUT, f32, 1, 128)
        
        acc_sum_tbuf = TBuf(f32, 128)
        acc_sq_tbuf = TBuf(f32, 128)
        sq_tbuf = TBuf(f32, 128)
        reduce_work_tbuf = TBuf(f32, 16)
        reduce_out_tbuf = TBuf(f32, 16)
        scalar_vec_tbuf = TBuf(f32, 128)
        
        acc_sum = Get(acc_sum_tbuf)
        acc_sq = Get(acc_sq_tbuf)
        sq = Get(sq_tbuf)
        reduce_work = Get(reduce_work_tbuf)
        reduce_out = Get(reduce_out_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        
        num_tiles: i32 = elements_per_batch // 128
        batch_index: i32 = blockIdx
        base_offset: i32 = batch_index * elements_per_batch
        
        # Initialize accumulators to zero
        Duplicate(acc_sum, 0.0, 128)
        Duplicate(acc_sq, 0.0, 128)
        
        # First pass: accumulate sum and sum of squares
        for t in range(num_tiles):
            offset: i32 = base_offset + t * 128
            x_tile = load_input(x_queue, x, offset, 128, f32)
            Mul(sq, x_tile, x_tile, 128)  # Compute square
            Add(acc_sum, acc_sum, x_tile, 128)  # Accumulate sum
            Add(acc_sq, acc_sq, sq, 128)  # Accumulate sum of squares
            FreeTensor(x_queue, x_tile)
        
        # Reduce to get total sum and sum of squares
        ReduceSum(reduce_out, acc_sum, reduce_work, 128)
        sum_x: f32 = reduce_out[[0]]
        ReduceSum(reduce_out, acc_sq, reduce_work, 128)
        sum_sq: f32 = reduce_out[[0]]
        
        # Compute mean and variance
        mean_val: f32 = sum_x / f32(elements_per_batch)
        mean_sq: f32 = mean_val * mean_val
        sq_mean: f32 = sum_sq / f32(elements_per_batch)
        var_val: f32 = sq_mean - mean_sq
        std_val: f32 = sqrt(var_val + eps)
        
        # Second pass: normalize
        for t in range(num_tiles):
            offset: i32 = base_offset + t * 128
            x_tile = load_input(x_queue, x, offset, 128, f32)
            z_tile = AllocTensor(z_queue)
            
            # Broadcast mean and std to vector
            Duplicate(scalar_vec, mean_val, 128)
            Sub(z_tile, x_tile, scalar_vec, 128)  # z_tile = x_tile - mean
            
            Duplicate(scalar_vec, std_val, 128)
            Div(z_tile, z_tile, scalar_vec, 128)  # z_tile = (x_tile - mean) / std
            
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, 128, f32)


KERNEL = aikg_kernelbench_40_layernorm_custom