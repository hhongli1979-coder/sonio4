import numpy as np


air_code='''
def aikg_kernelbench_37_frobeniusnorm_(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const F: i32 = 64;
    const D1: i32 = 16;
    const D2: i32 = 16;
    const TOTAL_ELEMENTS: i32 = B * F * D1 * D2;
    const TILE: i32 = 128;
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();

    if blockIdx < USED_CORES {
        mut sum_sq: f32 = 0.0;

        for tile_idx in 0..(TOTAL_ELEMENTS / TILE) {
            const offset = tile_idx * TILE;
            const x_tile = LocalTensor(VECIN, x, TILE, offset);
            const sq_tile = LocalTensor(VECCALC, f32, TILE);
            Mul(sq_tile, x_tile, x_tile, TILE);

            const reduce_dst = LocalTensor(VECCALC, f32, 1);
            const work_buf = LocalTensor(VECCALC, f32, 8);
            ReduceSum(reduce_dst, sq_tile, work_buf, TILE);

            const tile_sum = GetValue(reduce_dst, 0);
            sum_sq = sum_sq + tile_sum;
        }

        const norm_val = sqrt(sum_sq);

        for tile_idx in 0..(TOTAL_ELEMENTS / TILE) {
            const offset = tile_idx * TILE;
            const x_tile = LocalTensor(VECIN, x, TILE, offset);
            const z_tile = LocalTensor(VECOUT, z, TILE, offset);
            const norm_vec = LocalTensor(VECCALC, f32, TILE);
            Duplicate(norm_vec, norm_val, TILE);
            Div(z_tile, x_tile, norm_vec, TILE);
        }
    }
}
'''
