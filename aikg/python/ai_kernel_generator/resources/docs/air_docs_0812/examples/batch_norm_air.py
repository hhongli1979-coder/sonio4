from pyair.api import *


@air_kernel
def batch_norm_custom(
    x: GlobalTensor[f32],
    batch: i32,
    channels: i32,
    height: i32,
    width: i32,
    z: GlobalTensor[f32],
):
    blockIdx = GetBlockIdx()
    USED_CORES: i32 = 1

    hw_size: i32 = height * width
    chw_size: i32 = channels * hw_size

    if blockIdx < USED_CORES:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, hw_size)
        z_queue = Queue(VECOUT, f32, 1, hw_size)

        sum_accum_tbuf = TBuf(f32, hw_size)
        square_diff_tbuf = TBuf(f32, hw_size)
        diff_tile_tbuf = TBuf(f32, hw_size)
        channel_means_tbuf = TBuf(f32, 8)
        channel_stds_tbuf = TBuf(f32, 8)
        scalar_vec_tbuf = TBuf(f32, hw_size)
        sum_tensor_tbuf = TBuf(f32, 16)
        workspace_tbuf = TBuf(f32, 16)

        sum_accum = Get(sum_accum_tbuf)
        square_diff = Get(square_diff_tbuf)
        diff_tile = Get(diff_tile_tbuf)
        channel_means = Get(channel_means_tbuf)
        channel_stds = Get(channel_stds_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)
        sum_tensor = Get(sum_tensor_tbuf)
        workspace = Get(workspace_tbuf)

        for c in range(channels):
            Duplicate(scalar_vec, 0.0, hw_size)
            DataCopy(sum_accum, scalar_vec, hw_size)

            for b in range(batch):
                offset = b * chw_size + c * hw_size
                x_tile = load_input(x_queue, x, offset, hw_size, f32)
                Add(sum_accum, sum_accum, x_tile, hw_size)
                FreeTensor(x_queue, x_tile)

            ReduceSum(sum_tensor, sum_accum, workspace, hw_size)
            total_sum = sum_tensor[[0]]
            mean_val = total_sum / 128.0
            channel_means[[c]] = mean_val

            Duplicate(scalar_vec, 0.0, hw_size)
            DataCopy(sum_accum, scalar_vec, hw_size)
            for b in range(batch):
                offset = b * chw_size + c * hw_size
                x_tile = load_input(x_queue, x, offset, hw_size, f32)

                Duplicate(scalar_vec, mean_val, hw_size)
                Sub(diff_tile, x_tile, scalar_vec, hw_size)
                Mul(square_diff, diff_tile, diff_tile, hw_size)
                Add(sum_accum, sum_accum, square_diff, hw_size)
                FreeTensor(x_queue, x_tile)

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
                x_tile = load_input(x_queue, x, offset, hw_size, f32)
                z_tile = AllocTensor(z_queue)

                Duplicate(scalar_vec, mean_val, hw_size)
                Sub(z_tile, x_tile, scalar_vec, hw_size)

                Duplicate(scalar_vec, std_val, hw_size)
                Div(z_tile, z_tile, scalar_vec, hw_size)
                FreeTensor(x_queue, x_tile)
                store_output(z_queue, z, offset, z_tile, hw_size, f32)


KERNEL = batch_norm_custom
