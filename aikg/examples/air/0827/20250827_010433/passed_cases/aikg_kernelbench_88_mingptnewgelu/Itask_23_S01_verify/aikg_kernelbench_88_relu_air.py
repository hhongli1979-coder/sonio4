import numpy as np


air_code='''
def relu_custom(x : GlobalTensor<f16>, z : GlobalTensor<f16>) {
    // 127 行，每行 320 个元素;
    const BATCH_SIZE : i32 = 16;
    const DIM_SIZE : i32 = 16384;
    const TILE_LENGTH : i32 = 128;
    const TOTAL_CORES : i32 = 16;
    const blockIdx = GetBlockIdx();
    const USED_CORES : i32 = TOTAL_CORES;
    if blockIdx < USED_CORES {
        // 计算每个核心处理的行数;
        for row_idx in DIM_SIZE / TILE_LENGTH {
            const offset = blockIdx * DIM_SIZE + row_idx * TILE_LENGTH;
            const x_local = LocalTensor(VECIN, x, TILE_LENGTH, 0);
            const z_local = LocalTensor(VECOUT, z, TILE_LENGTH, 0);
            DataCopy(x_local, x[offset], TILE_LENGTH);
            Relu(z_local, x_local, TILE_LENGTH);
            DataCopy(z[offset], z_local, TILE_LENGTH);
        }
    }
}
'''
