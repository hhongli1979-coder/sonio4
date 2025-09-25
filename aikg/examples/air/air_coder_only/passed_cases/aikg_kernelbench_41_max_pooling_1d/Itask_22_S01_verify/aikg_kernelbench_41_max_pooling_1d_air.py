import numpy as np


KERNEL='''
def aikg_kernelbench_41_max_pooling_1d_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 16;
    const features: i32 = 64;
    const seq_length: i32 = 128;
    const kernel_size: i32 = 4;
    const stride: i32 = 2;
    const padding: i32 = 2;
    const dilation: i32 = 3;
    const output_length: i32 = ((seq_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1;
    const USED_CORES: i32 = 16;
    const block_idx: i32 = GetBlockIdx();
    if block_idx < USED_CORES {
        const total_pairs: i32 = batch_size * features;
        const per_core: i32 = total_pairs / USED_CORES;
        const start_index: i32 = block_idx * per_core;
        for i in 0..per_core {
            const global_idx: i32 = start_index + i;
            const batch_idx: i32 = global_idx / features;
            const feature_idx: i32 = global_idx % features;
            for out_seq in 0..output_length {
                mut max_val: f32 = -10000000000.0;
                const start: i32 = out_seq * stride;
                for j in 0..kernel_size {
                    const pos: i32 = start + j * dilation;
                    if pos >= padding && pos < padding + seq_length {
                        const s: i32 = pos - padding;
                        const input_index: i32 = batch_idx * features * seq_length + feature_idx * seq_length + s;
                        const val: f32 = x[input_index];
                        if val > max_val {
                            max_val = val;
                        }
                    }
                }
                const output_index: i32 = batch_idx * features * output_length + feature_idx * output_length + out_seq;
                z[output_index] = max_val;
            }
        }
    }
}
'''
