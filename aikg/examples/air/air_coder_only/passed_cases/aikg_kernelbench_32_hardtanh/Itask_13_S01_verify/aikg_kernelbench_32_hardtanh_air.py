import numpy as np


KERNEL='''
def aikg_kernelbench_32_hardtanh_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = batch_size;
    
    const block_idx = GetBlockIdx();
    if block_idx < USED_CORES {
        const loop_count: i32 = dim / TILE_LENGTH;  // 16384 / 128 = 128, exactly divisible
        const const_tensor = LocalTensor(VECCALC, f16, TILE_LENGTH);  // Temporary tensor for broadcasting constants
        
        for i in 0..loop_count by 1 {
            const offset: i32 = block_idx * dim + i * TILE_LENGTH;
            const actual_tile_length: i32 = TILE_LENGTH;  // No tail block since dim is divisible by TILE_LENGTH
            
            const x_local = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_local = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);
            
            // Compute max(x, -1.0)
            Duplicate(const_tensor, -1.0, actual_tile_length);
            Max(z_local, x_local, const_tensor, actual_tile_length);
            
            // Compute min(result, 1.0)
            Duplicate(const_tensor, 1.0, actual_tile_length);
            Min(z_local, z_local, const_tensor, actual_tile_length);
        }
    }
}
'''
