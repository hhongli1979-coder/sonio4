import numpy as np


KERNEL='''
def relu_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 15;
    const dim: i32 = 256;
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = batch_size;
    const block_idx: i32 = GetBlockIdx();
    if block_idx < USED_CORES {
        const batch_idx: i32 = block_idx;
        const BLOCK_LENGTH: i32 = dim;
        const loop_count: i32 = (BLOCK_LENGTH + TILE_LENGTH - 1) / TILE_LENGTH;
        for i in loop_count {
            const offset: i32 = batch_idx * dim + i * TILE_LENGTH;
            mut actual_tile_length: i32 = TILE_LENGTH;
            if i == loop_count - 1 {
                actual_tile_length = BLOCK_LENGTH - i * TILE_LENGTH;
            }
            const x_local = LocalTensor(VECIN, x, actual_tile_length, offset, TILE_LENGTH, 1);
            const z_local = LocalTensor(VECOUT, z, actual_tile_length, offset, TILE_LENGTH, 1);
            Relu(z_local, x_local, actual_tile_length);
        }
    }
}
'''
