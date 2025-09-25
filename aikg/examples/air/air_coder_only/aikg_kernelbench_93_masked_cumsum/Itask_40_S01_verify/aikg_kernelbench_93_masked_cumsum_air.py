import numpy as np


KERNEL='''
def aikg_kernelbench_93_masked_cumsum_custom(x: GlobalTensor<f32>, mask: GlobalTensor<i16>, z: GlobalTensor<f32>) {
    const dim0: i32 = 128;
    const dim1: i32 = 2048;
    const tile_len: i32 = 128;
    const num_tiles: i32 = dim1 / tile_len;  // 16
    const used_cores: i32 = 16;
    const batch_per_core: i32 = dim0 / used_cores;  // 8
    
    const block_idx = GetBlockIdx();
    
    if block_idx < used_cores {
        const start_batch = block_idx * batch_per_core;
        
        // 定义临时计算 tensor
        const mask_f32 = LocalTensor(VECCALC, f32, tile_len);
        const masked_x = LocalTensor(VECCALC, f32, tile_len);
        const cumsum_local = LocalTensor(VECCALC, f32, tile_len);
        const last_row_local = LocalTensor(VECCALC, f32, tile_len);
        const scalar_vec = LocalTensor(VECCALC, f32, tile_len);
        
        for local_batch in batch_per_core {
            const batch_idx = start_batch + local_batch;
            mut running_sum: f32 = 0.0;
            
            for tile_idx in num_tiles {
                const offset = batch_idx * dim1 + tile_idx * tile_len;
                
                // 读取输入 tile
                const x_local = LocalTensor(VECIN, x, tile_len, offset, tile_len, 1);
                const mask_local = LocalTensor(VECIN, mask, tile_len, offset, tile_len, 1);
                
                // 将 mask 转换为 f32
                Cast(mask_f32, mask_local, "Enum::RoundMode::CAST_NONE", tile_len);
                
                // 计算 masked_x = x * mask
                Mul(masked_x, x_local, mask_f32, tile_len);
                
                // 计算 tile 内的 cumsum
                CumSum(cumsum_local, last_row_local, masked_x, (1, tile_len));
                
                // 准备输出 tile
                const z_local = LocalTensor(VECOUT, z, tile_len, offset, tile_len, 1);
                
                // 广播 running_sum 并加到 cumsum_local 上
                Duplicate(scalar_vec, running_sum, tile_len);
                Add(z_local, cumsum_local, scalar_vec, tile_len);
                
                // 更新 running_sum
                running_sum = running_sum + cumsum_local[tile_len - 1];
            }
        }
    }
}
'''
