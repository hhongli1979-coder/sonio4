from pyair.api import *


@air_kernel
def rms_norm_custom(x: GlobalTensor[f32], B: i32, C: i32, H: i32, W: i32, z: GlobalTensor[f32]):
    HW: i32 = H * W
    CHW: i32 = C * HW
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = B

    if blockIdx < USED_CORES:
        pipe = Pipe()
        x_queue = Queue(VECIN, f32, 1, HW)
        z_queue = Queue(VECOUT, f32, 1, HW)
        batch_idx = blockIdx

        sum_sq_tbuf = TBuf(f32, HW)
        sq_tbuf = TBuf(f32, HW)
        mean_tbuf = TBuf(f32, HW)
        mean_eps_tbuf = TBuf(f32, HW)
        rms_tbuf = TBuf(f32, HW)
        scalar_vec_tbuf = TBuf(f32, HW)

        sum_sq = Get(sum_sq_tbuf)
        sq = Get(sq_tbuf)
        mean = Get(mean_tbuf)
        mean_eps = Get(mean_eps_tbuf)
        rms = Get(rms_tbuf)
        scalar_vec = Get(scalar_vec_tbuf)

        base = batch_idx * CHW
        Duplicate(scalar_vec, 0.0, HW)
        DataCopy(sum_sq, scalar_vec, HW)
        for c in range(C):
            offset = base + c * HW
            x_tile = load_input(x_queue, x, offset, HW, f32)
            Mul(sq, x_tile, x_tile, HW)
            Add(sum_sq, sum_sq, sq, HW)
            FreeTensor(x_queue, x_tile)

        Duplicate(scalar_vec, 64.0, HW)
        Div(mean, sum_sq, scalar_vec, HW)

        Duplicate(scalar_vec, 1e-5, HW)
        Add(mean_eps, mean, scalar_vec, HW)

        Sqrt(rms, mean_eps, HW)

        for c in range(C):
            offset = base + c * HW
            x_tile = load_input(x_queue, x, offset, HW, f32)
            z_tile = AllocTensor(z_queue)
            Div(z_tile, x_tile, rms, HW)
            FreeTensor(x_queue, x_tile)
            store_output(z_queue, z, offset, z_tile, HW, f32)


KERNEL = rms_norm_custom
