import numpy as np


KERNEL='''
def aikg_kernelbench_44_average_pooling_1d_custom(x : GlobalTensor<f16>, z : GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const in_channels: i32 = 32;
    const input_length: i32 = 128;
    const kernel_size: i32 = 4;
    const stride: i32 = 2;
    const padding: i32 = 1;
    const output_length: i32 = (input_length + 2 * padding - kernel_size) // stride + 1;
    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = batch_size;
    if block_idx < used_cores {
        const batch_idx: i32 = block_idx;
        for ch_idx in 0..in_channels by 1 {
            const input_offset: i32 = batch_idx * in_channels * input_length + ch_idx * input_length;
            const output_offset: i32 = batch_idx * in_channels * output_length + ch_idx * output_length;
            const input_tile = LocalTensor(VECIN, x, input_length, input_offset, input_length, 1);
            const output_tile = LocalTensor(VECOUT, z, output_length, output_offset, output_length, 1);
            for out_w in 0..output_length by 1 {
                const start_i: i32 = out_w * stride - padding;
                mut sum: f16 = 0.0;
                for k in 0..kernel_size by 1 {
                    const i: i32 = start_i + k;
                    if i >= 0 && i < input_length {
                        const val: f16 = input_tile[i];
                        sum = sum + val;
                    } else {
                        sum = sum + 0.0;
                    }
                }
                output_tile[out_w] = sum / (f16)kernel_size;
            }
        }
    }
}
'''
