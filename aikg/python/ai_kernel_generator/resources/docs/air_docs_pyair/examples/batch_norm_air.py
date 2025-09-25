from pyair.api import *


@air_kernel
def batch_norm_custom(
    x: GlobalTensor[f32],
    z: GlobalTensor[f32],
):
    batch: i32 = 2
    channels: i32 = 4
    height: i32 = 8
    width: i32 = 8
    hw_size: i32 = height * width
    blockIdx = GetBlockIdx()
    USED_CORES: i32 = 1
    chw_size: i32 = channels * hw_size

    if blockIdx < USED_CORES:
        sum_accum = LocalTensor(VECCALC, f32, hw_size)
        square_diff = LocalTensor(VECCALC, f32, hw_size)
        diff_tile = LocalTensor(VECCALC, f32, hw_size)
        channel_means = LocalTensor(VECCALC, f32, 8)
        channel_stds = LocalTensor(VECCALC, f32, 8)
        scalar_vec = LocalTensor(VECCALC, f32, hw_size)
        sum_tensor = LocalTensor(VECCALC, f32, 8)
        workspace = LocalTensor(VECCALC, f32, 8)

        for c in range(channels):
            Duplicate(sum_accum, 0.0, hw_size)
            for b in range(batch):
                offset = b * chw_size + c * hw_size
                x_tile = LocalTensor(VECIN, x, hw_size, offset, hw_size, 1)
                Add(sum_accum, sum_accum, x_tile, hw_size)

            ReduceSum(sum_tensor, sum_accum, workspace, hw_size)
            total_sum = sum_tensor[[0]]
            mean_val = total_sum / 128.0
            channel_means[[c]] = mean_val

            Duplicate(sum_accum, 0.0, hw_size)
            for b in range(batch):
                offset = b * chw_size + c * hw_size
                x_tile = LocalTensor(VECIN, x, hw_size, offset, hw_size, 1)

                Duplicate(scalar_vec, mean_val, hw_size)
                Sub(diff_tile, x_tile, scalar_vec, hw_size)
                Mul(square_diff, diff_tile, diff_tile, hw_size)
                Add(sum_accum, sum_accum, square_diff, hw_size)

            ReduceSum(sum_tensor, sum_accum, workspace, hw_size)
            variance_total = sum_tensor[[0]]
            variance_val = variance_total / 128.0
            std_val = sqrt(variance_val + 1e-5)
            channel_stds[[c]] = std_val

        for c in range(channels):
            mean_val = channel_means[[c]]
            std_val = channel_stds[[c]]
            for b in range(batch):
                offset = b * chw_size + c * hw_size
                x_tile = LocalTensor(VECIN, x, hw_size, offset, hw_size, 1)
                z_tile = LocalTensor(VECOUT, z, hw_size, offset, hw_size, 1)

                Duplicate(scalar_vec, mean_val, hw_size)
                Sub(z_tile, x_tile, scalar_vec, hw_size)

                Duplicate(scalar_vec, std_val, hw_size)
                Div(z_tile, z_tile, scalar_vec, hw_size)


KERNEL = batch_norm_custom
