import numpy as np


KERNEL='''
def aikg_kernelbench_42_max_pooling_2d_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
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
    
    const block_idx: i32 = GetBlockIdx();
    const USED_CORES: i32 = 16;
    
    if block_idx < USED_CORES {
        const channels_per_core: i32 = channels / USED_CORES;
        const start_ch: i32 = block_idx * channels_per_core;
        const end_ch: i32 = start_ch + channels_per_core;
        
        for b in 0..batch_size {
            for ch in start_ch..end_ch {
                for h in 0..output_h {
                    for w in 0..output_w {
                        mut max_val: f32 = -10000000000.0;
                        for kh in 0..kernel_size {
                            for kw in 0..kernel_size {
                                const input_h: i32 = h * stride + kh * dilation - padding;
                                const input_w: i32 = w * stride + kw * dilation - padding;
                                if input_h >= 0 && input_h < height && input_w >= 0 && input_w < width {
                                    const input_offset: i32 = b * channels * height * width + ch * height * width + input_h * width + input_w;
                                    const val: f32 = x[input_offset];
                                    if val > max_val {
                                        max_val = val;
                                    }
                                }
                            }
                        }
                        const output_offset: i32 = b * channels * output_h * output_w + ch * output_h * output_w + h * output_w + w;
                        z[output_offset] = max_val;
                    }
                }
            }
        }
    }
}
'''
