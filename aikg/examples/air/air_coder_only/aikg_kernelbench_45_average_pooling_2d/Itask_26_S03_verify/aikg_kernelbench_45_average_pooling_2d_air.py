import numpy as np


KERNEL='''
def aikg_kernelbench_45_average_pooling_2d_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const B: i32 = 16;
    const C: i32 = 64;
    const H: i32 = 256;
    const W: i32 = 256;
    const kernel_size: i32 = 3;
    const stride: i32 = 3;
    const padding: i32 = 0;
    const out_h: i32 = (H - kernel_size + 2 * padding) / stride + 1;
    const out_w: i32 = (W - kernel_size + 2 * padding) / stride + 1;
    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = 16;
    if block_idx < used_cores {
        const total_bc: i32 = B * C;
        const bc_per_core: i32 = total_bc / used_cores;
        for bc_index in 0..bc_per_core by 1 {
            const bc_idx: i32 = block_idx * bc_per_core + bc_index;
            const b: i32 = bc_idx / C;
            const c: i32 = bc_idx % C;
            for h_idx in 0..out_h by 1 {
                for w_idx in 0..out_w by 1 {
                    mut sum: f32 = 0.0;
                    for kh in 0..kernel_size by 1 {
                        for kw in 0..kernel_size by 1 {
                            const in_h: i32 = h_idx * stride + kh;
                            const in_w: i32 = w_idx * stride + kw;
                            if in_h >= 0 && in_h < H && in_w >= 0 && in_w < W {
                                const input_offset: i32 = b * C * H * W + c * H * W + in_h * W + in_w;
                                const val: f16 = x[input_offset];
                                sum = sum + (f32)(val);
                            }
                        }
                    }
                    const avg: f32 = sum / 9.0;
                    const output_offset: i32 = b * C * out_h * out_w + c * out_h * out_w + h_idx * out_w + w_idx;
                    z[output_offset] = (f16)(avg);
                }
            }
        }
    }
}
'''
