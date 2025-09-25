import numpy as np


KERNEL='''
def gelu_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const B: i32 = 16;
    const D: i32 = 16384;
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = B;
    
    const blockIdx: i32 = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        const base_offset: i32 = batch_idx * D;
        const loop_count: i32 = (D + TILE_LENGTH - 1) / TILE_LENGTH;
        
        const x_cube = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const inner = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const scale_inner = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const tanh_term = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const one_plus_tanh = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const half_x = LocalTensor(VECCALC, f16, TILE_LENGTH);
        const temp_scalar = LocalTensor(VECCALC, f16, TILE_LENGTH);
        
        for i in loop_count {
            const offset: i32 = base_offset + i * TILE_LENGTH;
            mut actual_tile_len: i32 = TILE_LENGTH;
            if i == loop_count - 1 {
                actual_tile_len = D - i * TILE_LENGTH;
            }
            
            const x_tile = LocalTensor(VECIN, x, actual_tile_len, offset, TILE_LENGTH, 1);
            const z_tile = LocalTensor(VECOUT, z, actual_tile_len, offset, TILE_LENGTH, 1);
            
            Mul(x_cube, x_tile, x_tile, actual_tile_len);
            Mul(x_cube, x_cube, x_tile, actual_tile_len);
            
            Duplicate(temp_scalar, 0.044715, actual_tile_len);
            Mul(inner, temp_scalar, x_cube, actual_tile_len);
            Add(inner, x_tile, inner, actual_tile_len);
            
            Duplicate(temp_scalar, 0.7978845608028654, actual_tile_len);
            Mul(scale_inner, temp_scalar, inner, actual_tile_len);
            
            Tanh(tanh_term, scale_inner, actual_tile_len);
            
            Duplicate(temp_scalar, 1.0, actual_tile_len);
            Add(one_plus_tanh, temp_scalar, tanh_term, actual_tile_len);
            
            Duplicate(temp_scalar, 0.5, actual_tile_len);
            Mul(half_x, temp_scalar, x_tile, actual_tile_len);
            
            Mul(z_tile, half_x, one_plus_tanh, actual_tile_len);
        }
    }
}
'''
