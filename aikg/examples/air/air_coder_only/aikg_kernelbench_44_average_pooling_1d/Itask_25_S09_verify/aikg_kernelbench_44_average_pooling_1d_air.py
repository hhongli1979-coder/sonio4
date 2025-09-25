import numpy as np


KERNEL='''
def aikg_kernelbench_44_average_pooling_1d_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const in_channels: i32 = 32;
    const input_length: i32 = 128;
    const kernel_size: i32 = 4;
    const stride: i32 = 2;
    const padding: i32 = 1;
    const output_length: i32 = (input_length + 2 * padding - kernel_size) // stride + 1;
    
    let block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = batch_size;
    
    if block_idx < used_cores {
        const batch_idx: i32 = block_idx;
        for ch_idx in 0..in_channels by 1 {
            for out_l in 0..output_length by 1 {
                mut sum: f16 = (f16)(0.0);
                for k in 0..kernel_size by 1 {
                    const in_l: i32 = out_l * stride - padding + k;
                    if in_l >= 0 && in_l < input_length {
                        const input_offset: i32 = batch_idx * in_channels * input_length + ch_idx * input_length + in_l;
                        const val: f16 = x[input_offset];
                        sum = sum + val;
                    }
                }
                const avg: f16 = sum / (f16)(kernel_size);
                const output_offset: i32 = batch_idx * in_channels * output_length + ch_idx * output_length + out_l;
                z[output_offset] = avg;
            }
        }
    }
}
'''
