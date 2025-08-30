import numpy as np


air_code='''
def aikg_kernelbench_41_max_pooling_1d(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const blockIdx = GetBlockIdx();
    const USED_CORES: i32 = 1;
    if blockIdx < USED_CORES {
        const batch_size: i32 = 16;
        const features: i32 = 64;
        const seq_length: i32 = 128;
        const kernel_size: i32 = 4;
        const stride: i32 = 2;
        const padding: i32 = 2;
        const dilation: i32 = 3;
        const output_length: i32 = (seq_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
        
        for batch in batch_size {
            for feature in features {
                for out_i in output_length {
                    mut max_val: f32 = -10000000000.0;
                    for k in kernel_size {
                        const index: i32 = out_i * stride + k * dilation - padding;
                        if index >= 0 && index < seq_length {
                            const input_offset: i32 = batch * features * seq_length + feature * seq_length + index;
                            const val: f32 = x[input_offset];
                            max_val = max(max_val, val);
                        }
                    }
                    const output_offset: i32 = batch * features * output_length + feature * output_length + out_i;
                    z[output_offset] = max_val;
                }
            }
        }
    }
}
'''
