import numpy as np


air_code='''
def aikg_kernelbench_44_average_pooling_1d(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const n: i32 = 16;
        const c: i32 = 32;
        const input_len: i32 = 128;
        const kernel_size: i32 = 4;
        const stride: i32 = 2;
        const padding: i32 = 1;
        const output_len: i32 = (input_len + 2 * padding - kernel_size) / stride + 1; // 计算输出长度: 64
        
        for batch_idx in n {
            for ch_idx in c {
                const input_offset: i32 = batch_idx * c * input_len + ch_idx * input_len;
                // 加载输入通道到 LocalTensor VECIN
                const x_vecin = LocalTensor(VECIN, x, input_len, input_offset);
                // 复制到 VECCALC 以便元素访问
                const x_calc = LocalTensor(VECCALC, f16, input_len);
                Add(x_calc, x_vecin, 0.0, input_len);
                
                // 创建输出缓存 LocalTensor
                const output_calc = LocalTensor(VECCALC, f16, output_len);
                
                for out_pos in output_len {
                    mut sum: f16 = (f16)0.0;
                    const start_idx: i32 = out_pos * stride - padding;
                    for k in kernel_size {
                        const in_idx: i32 = start_idx + k;
                        if in_idx >= 0 && in_idx < input_len {
                            const val: f16 = GetValue(x_calc, in_idx);
                            sum = sum + val;
                        }
                        // 越界时值为0，无需操作
                    }
                    const avg: f16 = sum / (f16)kernel_size;
                    SetValue(output_calc, out_pos, avg);
                }
                
                // 写入输出到全局内存
                const output_offset: i32 = batch_idx * c * output_len + ch_idx * output_len;
                const z_vecout = LocalTensor(VECOUT, z, output_len, output_offset);
                Add(z_vecout, output_calc, 0.0, output_len);
            }
        }
    }
}
'''
