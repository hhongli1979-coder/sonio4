import numpy as np


KERNEL='''
def aikg_kernelbench_43_Max_Pooling_3D_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const channels: i32 = 32;
    const depth: i32 = 64;
    const height: i32 = 64;
    const width: i32 = 64;
    const kernel_size: i32 = 3;
    const stride: i32 = 2;
    const padding: i32 = 1;
    const dilation: i32 = 3;
    const output_d: i32 = (depth + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const output_h: i32 = (height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const output_w: i32 = (width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const block_idx = GetBlockIdx();
    const USED_CORES: i32 = 1;
    if block_idx < USED_CORES {
        for b in batch_size {
            for c in channels {
                for d in output_d {
                    for h in output_h {
                        for w in output_w {
                            mut max_val: f32 = -10000000000.0;
                            for kd in kernel_size {
                                for kh in kernel_size {
                                    for kw in kernel_size {
                                        const d_index: i32 = d * stride + kd * dilation - padding;
                                        const h_index: i32 = h * stride + kh * dilation - padding;
                                        const w_index: i32 = w * stride + kw * dilation - padding;
                                        if d_index >= 0 && d_index < depth && h_index >= 0 && h_index < height && w_index >= 0 && w_index < width {
                                            const input_offset: i32 = b * channels * depth * height * width + c * depth * height * width + d_index * height * width + h_index * width + w_index;
                                            const val: f32 = x[input_offset];
                                            if val > max_val {
                                                max_val = val;
                                            }
                                        }
                                    }
                                }
                            }
                            const output_offset: i32 = b * channels * output_d * output_h * output_w + c * output_d * output_h * output_w + d * output_h * output_w + h * output_w + w;
                            z[output_offset] = max_val;
                        }
                    }
                }
            }
        }
    }
}
'''
