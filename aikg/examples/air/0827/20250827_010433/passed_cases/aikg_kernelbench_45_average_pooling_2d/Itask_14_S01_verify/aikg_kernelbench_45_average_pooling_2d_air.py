import numpy as np


air_code='''
def aikg_kernelbench_45_average_pooling_2d(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    const BATCH_SIZE: i32 = 16;
    const CHANNELS: i32 = 64;
    const HEIGHT: i32 = 256;
    const WIDTH: i32 = 256;
    const KERNEL_SIZE: i32 = 3;
    const STRIDE: i32 = 3;
    const PADDING: i32 = 0;
    const OUT_H: i32 = (HEIGHT - KERNEL_SIZE + 2 * PADDING) / STRIDE + 1;
    const OUT_W: i32 = (WIDTH - KERNEL_SIZE + 2 * PADDING) / STRIDE + 1;
    if blockIdx < USED_CORES {
        for batch in BATCH_SIZE {
            for channel in CHANNELS {
                for out_h in OUT_H {
                    for out_w in OUT_W {
                        const start_h = out_h * STRIDE - PADDING;
                        const start_w = out_w * STRIDE - PADDING;
                        mut sum: f32 = 0.0;
                        const num_elements: i32 = KERNEL_SIZE * KERNEL_SIZE;
                        for kh in KERNEL_SIZE {
                            for kw in KERNEL_SIZE {
                                const h_pos = start_h + kh;
                                const w_pos = start_w + kw;
                                const input_offset = batch * CHANNELS * HEIGHT * WIDTH + channel * HEIGHT * WIDTH + h_pos * WIDTH + w_pos;
                                const val: f16 = x[input_offset];
                                sum += (f32)val;
                            }
                        }
                        const avg: f32 = sum / (f32)num_elements;
                        const output_offset = batch * CHANNELS * OUT_H * OUT_W + channel * OUT_H * OUT_W + out_h * OUT_W + out_w;
                        z[output_offset] = (f16)avg;
                    }
                }
            }
        }
    }
}
'''
