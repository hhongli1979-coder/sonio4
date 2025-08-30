import numpy as np


air_code='''
def aikg_kernelbench_95_crossentropyloss(predictions: GlobalTensor<f32>, targets: GlobalTensor<i32>, z: GlobalTensor<f32>) {
    const USED_CORES: i32 = 1;
    const blockIdx = GetBlockIdx();
    if blockIdx < USED_CORES {
        const num_classes: i32 = 128;
        const batch_size: i32 = 1;
        
        // Load the entire predictions row
        const pred_local = LocalTensor(VECIN, predictions, num_classes, 0);
        
        // Step 1: Find max value using ReduceMax
        const max_val_buf = LocalTensor(VECCALC, f32, 8);
        const workspace_max = LocalTensor(VECCALC, f32, 8);
        ReduceMax(max_val_buf, pred_local, workspace_max, num_classes);
        const max_val: f32 = max_val_buf[0];
        
        // Step 2: Compute shifted = predictions - max_val
        const shifted_local = LocalTensor(VECCALC, f32, num_classes);
        Sub(shifted_local, pred_local, max_val, num_classes);
        
        // Step 3: Compute exp(shifted)
        const exp_shifted_local = LocalTensor(VECCALC, f32, num_classes);
        Exp(exp_shifted_local, shifted_local, num_classes);
        
        // Step 4: Compute sum of exp(shifted) using ReduceSum
        const sum_exp_buf = LocalTensor(VECCALC, f32, 8);
        const workspace_sum = LocalTensor(VECCALC, f32, 8);
        ReduceSum(sum_exp_buf, exp_shifted_local, workspace_sum, num_classes);
        const sum_exp: f32 = sum_exp_buf[0];
        
        // Step 5: Compute log(sum_exp) using Ln on a size-1 tensor
        const sum_exp_tensor = LocalTensor(VECCALC, f32, 1);
        SetValue(sum_exp_tensor, 0, sum_exp);
        const log_sum_exp_tensor = LocalTensor(VECCALC, f32, 1);
        Ln(log_sum_exp_tensor, sum_exp_tensor, 1);
        const log_sum_exp: f32 = log_sum_exp_tensor[0];
        
        // Step 6: Compute log_softmax = shifted - log_sum_exp
        const log_softmax_local = LocalTensor(VECCALC, f32, num_classes);
        Sub(log_softmax_local, shifted_local, log_sum_exp, num_classes);
        
        // Step 7: Get target index from targets global tensor
        const target_index: i32 = targets[0];
        
        // Step 8: Get the value at target_index from log_softmax_local
        const selected_val: f32 = GetValue(log_softmax_local, target_index);
        
        // Step 9: Compute loss = -selected_val
        const loss: f32 = -selected_val;
        
        // Output the loss
        z[0] = loss;
    }
}
'''
