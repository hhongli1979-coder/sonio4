import numpy as np


air_code='''
def aikg_kernelbench_36_rmsnorm_(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const BATCH: i32 = 16;
    const FEATURES: i32 = 64;
    const H: i32 = 16;
    const W: i32 = 16;
    const SPATIAL_SIZE: i32 = H * W; // 256
    const TOTAL_PER_BATCH: i32 = FEATURES * SPATIAL_SIZE; // 16384
    const USED_CORES: i32 = 16;
    const EPS: f32 = 1e-05;
    
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const base: i32 = blockIdx * TOTAL_PER_BATCH;
        const sum_sq = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
        Duplicate(sum_sq, 0.0, SPATIAL_SIZE);
        
        for c in FEATURES {
            const offset: i32 = base + c * SPATIAL_SIZE;
            const x_tile = LocalTensor(VECIN, x, SPATIAL_SIZE, offset);
            const sq = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
            Mul(sq, x_tile, x_tile, SPATIAL_SIZE);
            Add(sum_sq, sum_sq, sq, SPATIAL_SIZE);
        }
        
        const denom = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
        Duplicate(denom, (f32)FEATURES, SPATIAL_SIZE); // 64.0
        const mean = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
        Div(mean, sum_sq, denom, SPATIAL_SIZE);
        
        const eps_tile = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
        Duplicate(eps_tile, EPS, SPATIAL_SIZE);
        const mean_eps = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
        Add(mean_eps, mean, eps_tile, SPATIAL_SIZE);
        
        const rms = LocalTensor(VECCALC, f32, SPATIAL_SIZE);
        Sqrt(rms, mean_eps, SPATIAL_SIZE);
        
        for c in FEATURES {
            const offset: i32 = base + c * SPATIAL_SIZE;
            const x_tile = LocalTensor(VECIN, x, SPATIAL_SIZE, offset);
            const z_tile = LocalTensor(VECOUT, z, SPATIAL_SIZE, offset);
            Div(z_tile, x_tile, rms, SPATIAL_SIZE);
        }
    }
}
'''
