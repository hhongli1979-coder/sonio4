import numpy as np


air_code='''
def aikg_kernelbench_88_mingptnewgelu(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 16;
    const TILE_LENGTH: i32 = 128;
    const TOTAL_ELEMENTS: i32 = 32768; // 16 * 2048
    const ELEMENTS_PER_CORE: i32 = TOTAL_ELEMENTS / USED_CORES; // 2048
    const LOOP_COUNT: i32 = ELEMENTS_PER_CORE / TILE_LENGTH; // 16
    const FACTOR: f32 = 0.7978845608;
    const CUBIC_FACTOR: f32 = 0.044715;
    const HALF: f32 = 0.5;
    const ONE: f32 = 1.0;
    const ZERO: f32 = 0.0;
    
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        for i in LOOP_COUNT {
            const x_local = LocalTensor(VECIN, x, TILE_LENGTH, 0);
            const z_local = LocalTensor(VECOUT, z, TILE_LENGTH, 0);
            const offset = blockIdx * ELEMENTS_PER_CORE + i * TILE_LENGTH;
            DataCopy(x_local, x[offset], TILE_LENGTH);
            // Copy input to VECCALC
            const a = LocalTensor(VECCALC, f32, TILE_LENGTH);
            Add(a, x_local, ZERO, TILE_LENGTH);  // a = x
            
            // Temporary buffers
            const b = LocalTensor(VECCALC, f32, TILE_LENGTH);
            const c = LocalTensor(VECCALC, f32, TILE_LENGTH);
            
            // Compute x^2 in b
            Mul(b, a, a, TILE_LENGTH);  // b = x^2
            
            // Compute x^3 in c
            Mul(c, b, a, TILE_LENGTH);  // c = x^3
            
            // Scale by CUBIC_FACTOR
            Mul(c, c, CUBIC_FACTOR, TILE_LENGTH);  // c = 0.044715 * x^3
            
            // Compute x + cubic in b
            Add(b, a, c, TILE_LENGTH);  // b = x + cubic
            
            // Scale by FACTOR in c
            Mul(c, b, FACTOR, TILE_LENGTH);  // c = factor * (x + cubic)
            
            // Compute tanh in b
            Tanh(b, c, TILE_LENGTH);  // b = tanh(c)
            
            // Compute 1.0 + tanh in c
            Add(c, b, ONE, TILE_LENGTH);  // c = 1.0 + tanh
            
            // Compute x * (1 + tanh) in b
            Mul(b, a, c, TILE_LENGTH);  // b = x * c
            
            // Scale by 0.5 to output
            Mul(z_local, b, HALF, TILE_LENGTH);  // z = 0.5 * b
            DataCopy(z[offset], z_local, TILE_LENGTH);
        }
    }
}
'''
