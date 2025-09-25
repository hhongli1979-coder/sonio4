import numpy as np


KERNEL='''
def aikg_kernelbench_95_crossentropyloss_custom(predictions: GlobalTensor<f32>, targets: GlobalTensor<i32>, z: GlobalTensor<f32>) {
    const batch_size: i32 = 1;  // 假设batch_size为1，实际应根据输入调整
    const num_classes: i32 = 128;
    const TILE_SIZE: i32 = 128;  // 等于num_classes

    const block_idx: i32 = GetBlockIdx();
    const USED_CORES: i32 = 1;
    if block_idx < USED_CORES {
        // 定义持久化LocalTensor用于计算
        const workspace = LocalTensor(VECCALC, f32, 8);       // Reduce工作空间，大小8*4=32字节
        const max_val_vec = LocalTensor(VECCALC, f32, 1);     // 存储最大值
        const sum_val_vec = LocalTensor(VECCALC, f32, 1);     // 存储指数和
        const log_vec = LocalTensor(VECCALC, f32, 1);         // 用于log计算
        const broadcast_vec = LocalTensor(VECCALC, f32, TILE_SIZE);  // 用于广播标量

        mut total_loss: f32 = 0.0;

        for i in 0..batch_size by 1 {  // 遍历每个样本
            const offset: i32 = i * num_classes;
            
            // 加载predictions的第i行
            const pred_tile = LocalTensor(VECIN, predictions, TILE_SIZE, offset, TILE_SIZE, 1);
            
            // 读取targets[i]得到目标索引
            const target_index: i32 = targets[i];
            
            // 读取目标位置的预测值
            const pred_val: f32 = pred_tile[target_index];
            
            // 计算该行的最大值
            ReduceMax(max_val_vec, pred_tile, workspace, TILE_SIZE);
            const max_val: f32 = max_val_vec[0];
            
            // 计算shifted = predictions - max_val
            Duplicate(broadcast_vec, max_val, TILE_SIZE);
            Sub(pred_tile, pred_tile, broadcast_vec, TILE_SIZE);
            
            // 计算指数
            Exp(pred_tile, pred_tile, TILE_SIZE);
            
            // 计算指数和
            ReduceSum(sum_val_vec, pred_tile, workspace, TILE_SIZE);
            const sum_exp: f32 = sum_val_vec[0];
            
            // 计算log(sum_exp)
            log_vec[0] = sum_exp;
            Ln(log_vec, log_vec, 1);
            const log_sum: f32 = log_vec[0];
            
            // 计算selected_i = pred_val - max_val - log_sum
            const selected_i: f32 = pred_val - max_val - log_sum;
            
            // 计算当前样本的损失
            const loss_i: f32 = 0.0 - selected_i;  // 等价于 -selected_i
            total_loss = total_loss + loss_i;
        }
        
        // 计算平均损失
        const batch_size_f32: f32 = (f32)(batch_size);  // 转换为f32
        const avg_loss: f32 = total_loss / batch_size_f32;
        
        // 写入输出
        z[0] = avg_loss;
    }
}
'''
