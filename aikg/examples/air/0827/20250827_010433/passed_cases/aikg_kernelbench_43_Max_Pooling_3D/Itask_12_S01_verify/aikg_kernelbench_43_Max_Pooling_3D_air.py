import numpy as np


air_code='''
def aikg_kernelbench_43_Max_Pooling_3D(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const BATCH: i32 = 16;
        const CHANNELS: i32 = 32;
        const DEPTH: i32 = 64;
        const HEIGHT: i32 = 64;
        const WIDTH: i32 = 64;
        const KERNEL_SIZE: i32 = 3;
        const STRIDE: i32 = 2;
        const PADDING: i32 = 1;
        const DILATION: i32 = 3;

        const OUTPUT_D: i32 = (DEPTH + 2 * PADDING - DILATION * (KERNEL_SIZE - 1) - 1) / STRIDE + 1;
        const OUTPUT_H: i32 = (HEIGHT + 2 * PADDING - DILATION * (KERNEL_SIZE - 1) - 1) / STRIDE + 1;
        const OUTPUT_W: i32 = (WIDTH + 2 * PADDING - DILATION * (KERNEL_SIZE - 1) - 1) / STRIDE + 1;

        for batch_idx in BATCH {
            for ch_idx in CHANNELS {
                for out_d in OUTPUT_D {
                    for out_h in OUTPUT_H {
                        for out_w in OUTPUT_W {
                            mut max_val: f32 = -10000000000.0;

                            for kd in KERNEL_SIZE {
                                for kh in KERNEL_SIZE {
                                    for kw in KERNEL_SIZE {
                                        const in_d_raw: i32 = out_d * STRIDE + kd * DILATION - PADDING;
                                        const in_h_raw: i32 = out_h * STRIDE + kh * DILATION - PADDING;
                                        const in_w_raw: i32 = out_w * STRIDE + kw * DILATION - PADDING;

                                        if in_d_raw >= 0 && in_d_raw < DEPTH && in_h_raw >= 0 && in_h_raw < HEIGHT && in_w_raw >= 0 && in_w_raw < WIDTH {
                                            const input_offset: i32 = batch_idx * CHANNELS * DEPTH * HEIGHT * WIDTH + ch_idx * DEPTH * HEIGHT * WIDTH + in_d_raw * HEIGHT * WIDTH + in_h_raw * WIDTH + in_w_raw;
                                            const val: f32 = x[input_offset];
                                            max_val = max(max_val, val);
                                        }
                                    }
                                }
                            }

                            const output_offset: i32 = batch_idx * CHANNELS * OUTPUT_D * OUTPUT_H * OUTPUT_W + ch_idx * OUTPUT_D * OUTPUT_H * OUTPUT_W + out_d * OUTPUT_H * OUTPUT_W + out_h * OUTPUT_W + out_w;
                            z[output_offset] = max_val;
                        }
                    }
                }
            }
        }
    }
}
'''
