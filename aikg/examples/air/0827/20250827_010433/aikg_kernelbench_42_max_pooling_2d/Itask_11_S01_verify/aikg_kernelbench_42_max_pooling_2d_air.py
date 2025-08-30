import numpy as np


air_code='''
def aikg_kernelbench_42_max_pooling_2d(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const blockIdx = GetBlockIdx();
    const USED_CORES: i32 = 1;
    if blockIdx < USED_CORES {
        const batch_size: i32 = 16;
        const channels: i32 = 32;
        const height: i32 = 128;
        const width: i32 = 128;
        const kernel_size: i32 = 2;
        const stride: i32 = 2;
        const padding: i32 = 1;
        const dilation: i32 = 3;
        
        const output_h: i32 = (height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
        const output_w: i32 = (width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
        
        for b in batch_size {
            for c in channels {
                for h_out in output_h {
                    for w_out in output_w {
                        mut max_val: f32 = -10000000000.0;
                        for kh in kernel_size {
                            for kw in kernel_size {
                                const h_in: i32 = h_out * stride + kh * dilation - padding;
                                const w_in: i32 = w_out * stride + kw * dilation - padding;
                                if h_in >= 0 && h_in < height && w_in >= 0 && w_in < width {
                                    const input_offset: i32 = b * channels * height * width + c * height * width + h_in * width + w_in;
                                    const val: f32 = x[input_offset];
                                    max_val = max(max_val, val);
                                }
                            }
                        }
                        const output_offset: i32 = b * channels * output_h * output_w + c * output_h * output_w + h_out * output_w + w_out;
                        z[output_offset] = max_val;
                    }
                }
            }
        }
    }
}
'''
