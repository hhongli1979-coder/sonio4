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

    var block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = 1;

    if block_idx < used_cores {
        for batch in batch_size {
            for channel in in_channels {
                for out_l in output_length {
                    mut sum_val: f16 = 0.0;
                    const start_index: i32 = out_l * stride - padding;
                    for k in kernel_size {
                        const input_index: i32 = start_index + k;
                        if input_index >= 0 && input_index < input_length {
                            const offset: i32 = batch * in_channels * input_length + channel * input_length + input_index;
                            sum_val = sum_val + x[offset];
                        }
                    }
                    const avg_val: f16 = sum_val / (f16)(kernel_size);
                    const output_offset: i32 = batch * in_channels * output_length + channel * output_length + out_l;
                    z[output_offset] = avg_val;
                }
            }
        }
    }
}
'''
