import numpy as np


KERNEL='''
def aikg_kernelbench_46_average_pooling_3d_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 2;
    const channels: i32 = 32;
    const d: i32 = 64;
    const h: i32 = 64;
    const w: i32 = 64;
    const kernel_size: i32 = 3;
    const stride: i32 = 2;
    const padding: i32 = 1;
    const output_d: i32 = (d + 2 * padding - kernel_size) / stride + 1;
    const output_h: i32 = (h + 2 * padding - kernel_size) / stride + 1;
    const output_w: i32 = (w + 2 * padding - kernel_size) / stride + 1;
    const block_idx = GetBlockIdx();
    const used_cores: i32 = 16;
    if block_idx < used_cores {
        const total_planes: i32 = batch_size * channels;
        const planes_per_core: i32 = total_planes / used_cores;
        const start_plane: i32 = block_idx * planes_per_core;
        const end_plane: i32 = start_plane + planes_per_core;
        for plane_idx in start_plane..end_plane by 1 {
            const batch: i32 = plane_idx / channels;
            const channel: i32 = plane_idx % channels;
            for out_d in 0..output_d by 1 {
                for out_h in 0..output_h by 1 {
                    for out_w in 0..output_w by 1 {
                        mut sum: f16 = 0.0;
                        const window_size: f16 = 27.0;
                        for kd in 0..kernel_size by 1 {
                            for kh in 0..kernel_size by 1 {
                                for kw in 0..kernel_size by 1 {
                                    const in_d: i32 = out_d * stride - padding + kd;
                                    const in_h: i32 = out_h * stride - padding + kh;
                                    const in_w: i32 = out_w * stride - padding + kw;
                                    mut val: f16 = 0.0;
                                    if in_d >= 0 && in_d < d && in_h >= 0 && in_h < h && in_w >= 0 && in_w < w {
                                        const input_index: i32 = batch * channels * d * h * w + channel * d * h * w + in_d * h * w + in_h * w + in_w;
                                        val = x[input_index];
                                    }
                                    sum = sum + val;
                                }
                            }
                        }
                        const avg: f16 = sum / window_size;
                        const output_index: i32 = batch * channels * output_d * output_h * output_w + channel * output_d * output_h * output_w + out_d * output_h * output_w + out_h * output_w + out_w;
                        z[output_index] = avg;
                    }
                }
            }
        }
    }
}
'''
