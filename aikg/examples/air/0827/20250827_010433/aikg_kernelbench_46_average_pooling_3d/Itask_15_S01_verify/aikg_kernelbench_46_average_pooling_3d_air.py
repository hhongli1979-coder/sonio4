import numpy as np


air_code='''
def aikg_kernelbench_46_average_pooling_3d(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const batch_size: i32 = 16;
        const channels: i32 = 32;
        const depth: i32 = 64;
        const height: i32 = 64;
        const width: i32 = 64;
        const kernel_size: i32 = 3;
        const stride: i32 = 2;
        const padding: i32 = 1;
        const output_d: i32 = (depth + 2 * padding - kernel_size) / stride + 1;
        const output_h: i32 = (height + 2 * padding - kernel_size) / stride + 1;
        const output_w: i32 = (width + 2 * padding - kernel_size) / stride + 1;
        for batch_idx in batch_size {
            for ch_idx in channels {
                for out_d in output_d {
                    for out_h in output_h {
                        for out_w in output_w {
                            mut sum_val: f32 = 0.0;
                            for kd in kernel_size {
                                for kh in kernel_size {
                                    for kw in kernel_size {
                                        const in_d: i32 = out_d * stride + kd - padding;
                                        const in_h: i32 = out_h * stride + kh - padding;
                                        const in_w: i32 = out_w * stride + kw - padding;
                                        if in_d >= 0 && in_d < depth && in_h >= 0 && in_h < height && in_w >= 0 && in_w < width {
                                            const input_offset: i32 = batch_idx * channels * depth * height * width + ch_idx * depth * height * width + in_d * height * width + in_h * width + in_w;
                                            const val: f16 = x[input_offset];
                                            sum_val = sum_val + (f32)val;
                                        }
                                    }
                                }
                            }
                            const avg_val: f16 = (f16)(sum_val / 27.0);
                            const output_offset: i32 = batch_idx * channels * output_d * output_h * output_w + ch_idx * output_d * output_h * output_w + out_d * output_h * output_w + out_h * output_w + out_w;
                            z[output_offset] = avg_val;
                        }
                    }
                }
            }
        }
    }
}
'''
