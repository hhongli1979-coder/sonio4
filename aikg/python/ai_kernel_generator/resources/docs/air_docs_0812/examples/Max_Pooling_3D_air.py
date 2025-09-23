from pyair.api import *

kernel_size: i32 = 3
stride: i32 = 2
padding: i32 = 1
dilation: i32 = 3


@air_kernel
def Max_Pooling_3D_custom(
    x: GlobalTensor[f32],
    n: i32,
    c: i32,
    d: i32,
    h: i32,
    w: i32,
    z: GlobalTensor[f32],
):
    block_idx = GetBlockIdx()
    used_cores: i32 = 1
    if block_idx < used_cores:
        pipe = Pipe()
        output_d: i32 = (d + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        output_h: i32 = (h + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        output_w: i32 = (w + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        for batch_idx in range(n):
            for ch_idx in range(c):
                for out_d in range(output_d):
                    for out_h in range(output_h):
                        for out_w in range(output_w):
                            max_val: mut[f32] = -1e10
                            for kd in range(kernel_size):
                                for kh in range(kernel_size):
                                    for kw in range(kernel_size):
                                        padded_d_pos = out_d * stride + kd * dilation
                                        padded_h_pos = out_h * stride + kh * dilation
                                        padded_w_pos = out_w * stride + kw * dilation
                                        in_d = padded_d_pos - padding
                                        in_h = padded_h_pos - padding
                                        in_w = padded_w_pos - padding
                                        if in_d >= 0 and in_d < d and in_h >= 0 and in_h < h and in_w >= 0 and in_w < w:
                                            input_offset = batch_idx * c * d * h * w + ch_idx * d * h * w + in_d * h * w + in_h * w + in_w
                                            val: f32 = x[[input_offset]]
                                            max_val = max(max_val, val)
                            output_offset = batch_idx * c * output_d * output_h * output_w + ch_idx * output_d * output_h * output_w + out_d * output_h * output_w + out_h * output_w + out_w
                            z[[output_offset]] = max_val


KERNEL = Max_Pooling_3D_custom
