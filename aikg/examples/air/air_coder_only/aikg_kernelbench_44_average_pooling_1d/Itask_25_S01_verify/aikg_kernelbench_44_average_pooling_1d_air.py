import numpy as np


KERNEL='''
def aikg_kernelbench_44_average_pooling_1d_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const batch_size: i32 = 16;
    const in_channels: i32 = 32;
    const input_length: i32 = 128;
    const kernel_size: i32 = 4;
    const stride: i32 = 2;
    const padding: i32 = 1;
    const output_length: i32 = (input_length + 2 * padding - kernel_size) / stride + 1;
    const total_tasks: i32 = batch_size * in_channels;
    const USED_CORES: i32 = 16;
    const block_idx: i32 = GetBlockIdx();
    if block_idx < USED_CORES {
        const tasks_per_core: i32 = (total_tasks + USED_CORES - 1) / USED_CORES;
        const start_task: i32 = block_idx * tasks_per_core;
        mut end_task: i32 = start_task + tasks_per_core;
        if end_task > total_tasks {
            end_task = total_tasks;
        }
        for task_idx in start_task..end_task {
            const batch: i32 = task_idx / in_channels;
            const channel: i32 = task_idx % in_channels;
            for out_t in 0..output_length {
                const start_idx: i32 = out_t * stride - padding;
                mut sum: f16 = 0.0;
                for k in 0..kernel_size {
                    const input_idx: i32 = start_idx + k;
                    const original_idx: i32 = input_idx - padding;
                    if original_idx >= 0 && original_idx < input_length {
                        const input_offset: i32 = batch * in_channels * input_length + channel * input_length + original_idx;
                        sum = sum + x[input_offset];
                    }
                }
                const avg: f16 = sum / (f16)(kernel_size);
                const output_offset: i32 = batch * in_channels * output_length + channel * output_length + out_t;
                z[output_offset] = avg;
            }
        }
    }
}
'''
