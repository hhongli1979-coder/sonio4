from pyair.api import *


@air_kernel
def rms_norm_custom(x: GlobalTensor[f32], z: GlobalTensor[f32]):
    B: i32 = 16
    C: i32 = 64
    H: i32 = 16
    W: i32 = 32
    HW: i32 = H * W
    CHW: i32 = C * HW
    blockIdx: i32 = GetBlockIdx()
    USED_CORES: i32 = B

    if blockIdx < USED_CORES:
        batch_idx = blockIdx

        sum_sq = LocalTensor(VECCALC, f32, HW)
        sq = LocalTensor(VECCALC, f32, HW)
        mean = LocalTensor(VECCALC, f32, HW)
        mean_eps = LocalTensor(VECCALC, f32, HW)
        rms = LocalTensor(VECCALC, f32, HW)
        scalar_vec = LocalTensor(VECCALC, f32, HW)

        base = batch_idx * CHW
        Duplicate(sum_sq, 0.0, HW)
        for c in range(C):
            offset = base + c * HW
            x_tile = LocalTensor(VECIN, x, HW, offset, HW, 1)
            Mul(sq, x_tile, x_tile, HW)
            Add(sum_sq, sum_sq, sq, HW)

        Duplicate(scalar_vec, 64.0, HW)
        Div(mean, sum_sq, scalar_vec, HW)

        Duplicate(scalar_vec, 1e-5, HW)
        Add(mean_eps, mean, scalar_vec, HW)

        Sqrt(rms, mean_eps, HW)

        for c in range(C):
            offset = base + c * HW
            x_tile = LocalTensor(VECIN, x, HW, offset, HW, 1)
            z_tile = LocalTensor(VECOUT, z, HW, offset, HW, 1)
            Div(z_tile, x_tile, rms, HW)


KERNEL = rms_norm_custom
