import numpy as np


KERNEL='''
def hingeloss_custom(predictions: GlobalTensor<f32>, targets: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const dim0: i32 = 128;
    const dim1: i32 = 1;
    const total_elements: i32 = dim0 * dim1;
    const block_idx: i32 = GetBlockIdx();
    const used_cores: i32 = 1;
    if block_idx < used_cores {
        const one_tensor = LocalTensor(VECCALC, f32, total_elements);
        const prod_tensor = LocalTensor(VECCALC, f32, total_elements);
        const loss_tensor = LocalTensor(VECCALC, f32, total_elements);
        const clipped_tensor = LocalTensor(VECCALC, f32, total_elements);
        const sum_dst = LocalTensor(VECCALC, f32, 1);
        const workspace = LocalTensor(VECCALC, f32, 8);
        const predictions_tile = LocalTensor(VECIN, predictions, total_elements, 0, total_elements, 1);
        const targets_tile = LocalTensor(VECIN, targets, total_elements, 0, total_elements, 1);
        Duplicate(one_tensor, 1.0, total_elements);
        Mul(prod_tensor, predictions_tile, targets_tile, total_elements);
        Sub(loss_tensor, one_tensor, prod_tensor, total_elements);
        Relu(clipped_tensor, loss_tensor, total_elements);
        ReduceSum(sum_dst, clipped_tensor, workspace, total_elements);
        const sum_val: f32 = sum_dst[0];
        const avg_loss: f32 = sum_val / (f32)(total_elements);
        z[0] = avg_loss;
    }
}
'''
