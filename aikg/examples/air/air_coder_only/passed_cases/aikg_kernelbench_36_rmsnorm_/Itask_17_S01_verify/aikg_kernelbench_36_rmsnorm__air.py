import numpy as np


KERNEL='''
def aikg_kernelbench_36_rmsnorm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const C: i32 = 64;
    const H: i32 = 16;
    const W: i32 = 16;
    const HW: i32 = H * W;
    const CHW: i32 = C * HW;
    const TILE: i32 = 128;
    const num_tiles: i32 = 2;
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = B;
    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        const sum_sq: LocalTensor<f32> = LocalTensor(VECCALC, f32, TILE);
        const sq: LocalTensor<f32> = LocalTensor(VECCALC, f32, TILE);
        const mean: LocalTensor<f32> = LocalTensor(VECCALC, f32, TILE);
        const mean_eps: LocalTensor<f32> = LocalTensor(VECCALC, f32, TILE);
        const rms: LocalTensor<f32> = LocalTensor(VECCALC, f32, TILE);
        const scalar_vec: LocalTensor<f32> = LocalTensor(VECCALC, f32, TILE);
        for tile_idx in 0..num_tiles by 1 {
            const start_pos: i32 = tile_idx * TILE;
            mut tile_len: i32 = TILE;
            if tile_idx == num_tiles - 1 {
                tile_len = HW - start_pos;
            }
            Duplicate(sum_sq, 0.0, tile_len);
            for c in 0..C by 1 {
                const offset: i32 = batch_idx * CHW + c * HW + start_pos;
                const x_tile: LocalTensor<f32> = LocalTensor(VECIN, x, tile_len, offset, TILE, 1);
                Mul(sq, x_tile, x_tile, tile_len);
                Add(sum_sq, sum_sq, sq, tile_len);
            }
            Duplicate(scalar_vec, 64.0, tile_len);
            Div(mean, sum_sq, scalar_vec, tile_len);
            Duplicate(scalar_vec, 1e-05, tile_len);
            Add(mean_eps, mean, scalar_vec, tile_len);
            Sqrt(rms, mean_eps, tile_len);
            for c in 0..C by 1 {
                const offset: i32 = batch_idx * CHW + c * HW + start_pos;
                const x_tile: LocalTensor<f32> = LocalTensor(VECIN, x, tile_len, offset, TILE, 1);
                const z_tile: LocalTensor<f32> = LocalTensor(VECOUT, z, tile_len, offset, TILE, 1);
                Div(z_tile, x_tile, rms, tile_len);
            }
        }
    }
}
'''
