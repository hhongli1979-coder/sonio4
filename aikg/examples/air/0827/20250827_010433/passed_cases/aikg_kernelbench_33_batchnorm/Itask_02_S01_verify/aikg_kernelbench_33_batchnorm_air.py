import numpy as np


air_code='''
def aikg_kernelbench_33_batchnorm(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const BATCH: i32 = 4;
    const CHANNELS: i32 = 4;
    const HEIGHT: i32 = 16;
    const WIDTH: i32 = 16;
    const HW_SIZE: i32 = HEIGHT * WIDTH; // 256
    const CHW_SIZE: i32 = CHANNELS * HW_SIZE; // 1024
    const EPS: f32 = 1e-05;
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const means = LocalTensor(VECCALC, f32, 8); // 存储均值，最小分配8元素
        const variances = LocalTensor(VECCALC, f32, 8); // 存储方差
        
        // 计算每个通道的均值
        for c in CHANNELS {
            const sum_acc = LocalTensor(VECCALC, f32, HW_SIZE);
            Duplicate(sum_acc, 0.0, HW_SIZE);
            for b in BATCH {
                const offset = b * CHW_SIZE + c * HW_SIZE;
                const data = LocalTensor(VECIN, x, HW_SIZE, offset);
                Add(sum_acc, sum_acc, data, HW_SIZE);
            }
            const total_sum = LocalTensor(VECCALC, f32, 8);
            const work_buf = LocalTensor(VECCALC, f32, 8);
            ReduceSum(total_sum, sum_acc, work_buf, HW_SIZE);
            const mean_val: f32 = total_sum[0] / 1024.0; // BATCH * HW_SIZE = 1024
            means[c] = mean_val;
        }
        
        // 计算每个通道的方差
        for c in CHANNELS {
            const mean_val = means[c];
            const sq_diff_acc = LocalTensor(VECCALC, f32, HW_SIZE);
            Duplicate(sq_diff_acc, 0.0, HW_SIZE);
            for b in BATCH {
                const offset = b * CHW_SIZE + c * HW_SIZE;
                const data = LocalTensor(VECIN, x, HW_SIZE, offset);
                const diff = LocalTensor(VECCALC, f32, HW_SIZE);
                Sub(diff, data, mean_val, HW_SIZE);
                const sq_diff = LocalTensor(VECCALC, f32, HW_SIZE);
                Mul(sq_diff, diff, diff, HW_SIZE);
                Add(sq_diff_acc, sq_diff_acc, sq_diff, HW_SIZE);
            }
            const total_sq = LocalTensor(VECCALC, f32, 8);
            const work_buf2 = LocalTensor(VECCALC, f32, 8);
            ReduceSum(total_sq, sq_diff_acc, work_buf2, HW_SIZE);
            const variance_val: f32 = total_sq[0] / 1024.0;
            variances[c] = variance_val;
        }
        
        // 归一化
        for c in CHANNELS {
            const mean_val = means[c];
            const variance_val = variances[c];
            const std_val: f32 = sqrt(variance_val + EPS);
            for b in BATCH {
                const offset = b * CHW_SIZE + c * HW_SIZE;
                const data = LocalTensor(VECIN, x, HW_SIZE, offset);
                const out = LocalTensor(VECOUT, z, HW_SIZE, offset);
                const diff = LocalTensor(VECCALC, f32, HW_SIZE);
                Sub(diff, data, mean_val, HW_SIZE);
                Div(out, diff, std_val, HW_SIZE);
            }
        }
    }
}
'''
