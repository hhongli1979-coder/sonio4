import numpy as np


KERNEL='''
def max_reduction_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const dim1: i32 = 256;
    const dim2: i32 = 256;
    const tile_len: i32 = 128;

    const block_idx = GetBlockIdx();
    const used_cores: i32 = batch_size;

    if block_idx < used_cores {
        for dim2_start in 0..dim2 by tile_len {
            mut current_len: i32 = tile_len;
            if dim2 - dim2_start < tile_len {
                current_len = dim2 - dim2_start;
            }

            const output_offset = block_idx * dim2 + dim2_start;
            const output_block = LocalTensor(VECOUT, z, current_len, output_offset, tile_len, 1);
            Duplicate(output_block, -10000000000.0, current_len);

            for dim1_idx in 0..dim1 {
                const input_offset = block_idx * dim1 * dim2 + dim1_idx * dim2 + dim2_start;
                const input_block = LocalTensor(VECIN, x, current_len, input_offset, tile_len, 1);
                Max(output_block, output_block, input_block, current_len);
            }
        }
    }
}
'''
