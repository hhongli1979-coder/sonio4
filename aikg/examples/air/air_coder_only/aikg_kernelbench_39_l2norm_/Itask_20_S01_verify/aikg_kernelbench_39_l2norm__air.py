import numpy as np


KERNEL='''
def l2_norm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const DIM: i32 = 16384;
    const TILE: i32 = 128;
    const USED_CORES: i32 = B;
    const epsilon: f32 = 1e-12;

    const blockIdx: i32 = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch_idx: i32 = blockIdx;
        const sum_sq = LocalTensor(VECCALC, f32, 1);
        Duplicate(sum_sq, 0.0, 1);

        const work_tensor = LocalTensor(VECCALC, f32, 8);

        for start in 0..DIM by TILE {
            mut tile_len: i32 = TILE;
            if start + TILE > DIM {
                tile_len = DIM - start;
            }
            const offset_x: i32 = batch_idx * DIM + start;
            const x_tile = LocalTensor(VECIN, x, tile_len, offset_x, tile_len, 1);
            const sq_tile = LocalTensor(VECCALC, f32, tile_len);
            Mul(sq_tile, x_tile, x_tile, tile_len);
            const partial_sum = LocalTensor(VECCALC, f32, 1);
            ReduceSum(partial_sum, sq_tile, work_tensor, tile_len);
            Add(sum_sq, sum_sq, partial_sum, 1);
        }

        const sum_sq_val: f32 = sum_sq[0];
        const l2_norm_scalar: f32 = sqrt(sum_sq_val + epsilon);

        for start in 0..DIM by TILE {
            mut tile_len: i32 = TILE;
            if start + TILE > DIM {
                tile_len = DIM - start;
            }
            const offset_x: i32 = batch_idx * DIM + start;
            const x_tile = LocalTensor(VECIN, x, tile_len, offset_x, tile_len, 1);
            const z_tile = LocalTensor(VECOUT, z, tile_len, offset_x, tile_len, 1);
            const norm_vec = LocalTensor(VECCALC, f32, tile_len);
            Duplicate(norm_vec, l2_norm_scalar, tile_len);
            Div(z_tile, x_tile, norm_vec, tile_len);
        }
    }
}
'''
