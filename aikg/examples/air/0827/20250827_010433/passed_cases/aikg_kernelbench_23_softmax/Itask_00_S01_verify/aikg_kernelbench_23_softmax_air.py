import numpy as np


air_code='''
def aikg_kernelbench_23_softmax(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 16;
    const batch_size: i32 = 16;
    const dim: i32 = 16384;
    const tile_size: i32 = 128;
    const num_tiles: i32 = 128;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const row_offset: i32 = blockIdx * dim;
        const max_vec = LocalTensor(VECCALC, f32, tile_size);
        Duplicate(max_vec, -3.4e+38, tile_size);
        for tile_idx in num_tiles {
            const offset: i32 = row_offset + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            Max(max_vec, max_vec, x_tile, tile_size);
        }
        const final_max = LocalTensor(VECCALC, f32, 8);
        const workspace1 = LocalTensor(VECCALC, f32, 8);
        ReduceMax(final_max, max_vec, workspace1, tile_size);
        const max_val: f32 = final_max[0];
        const exp_accumulator = LocalTensor(VECCALC, f32, tile_size);
        Duplicate(exp_accumulator, 0.0, tile_size);
        for tile_idx in num_tiles {
            const offset: i32 = row_offset + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            const shifted = LocalTensor(VECCALC, f32, tile_size);
            Sub(shifted, x_tile, max_val, tile_size);
            const exp_tile = LocalTensor(VECCALC, f32, tile_size);
            Exp(exp_tile, shifted, tile_size);
            Add(exp_accumulator, exp_accumulator, exp_tile, tile_size);
        }
        const sum_result = LocalTensor(VECCALC, f32, 8);
        const workspace2 = LocalTensor(VECCALC, f32, 8);
        ReduceSum(sum_result, exp_accumulator, workspace2, tile_size);
        const exp_sum: f32 = sum_result[0];
        for tile_idx in num_tiles {
            const offset: i32 = row_offset + tile_idx * tile_size;
            const x_tile = LocalTensor(VECIN, x, tile_size, offset);
            const shifted = LocalTensor(VECCALC, f32, tile_size);
            Sub(shifted, x_tile, max_val, tile_size);
            const exp_tile = LocalTensor(VECCALC, f32, tile_size);
            Exp(exp_tile, shifted, tile_size);
            const z_tile = LocalTensor(VECOUT, z, tile_size, offset);
            Div(z_tile, exp_tile, exp_sum, tile_size);
        }
    }
}
'''
