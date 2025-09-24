import numpy as np

from pyair.api import *

@air_kernel
def aikg_kernelbench_45_average_pooling_2d_custom(
    x: GlobalTensor[f16],
    B: i32,
    C: i32,
    H: i32,
    W: i32,
    z: GlobalTensor[f16],
):
    kernel_size: i32 = 3
    stride: i32 = 3
    padding: i32 = 0
    block_idx = GetBlockIdx()
    used_cores: i32 = 16
    if block_idx < used_cores:
        pipe = Pipe()
        out_h: i32 = (H + 2 * padding - kernel_size) // stride + 1
        out_w: i32 = (W + 2 * padding - kernel_size) // stride + 1
        total_out: i32 = B * C * out_h * out_w
        elements_per_core: i32 = total_out // used_cores
        start_idx: i32 = block_idx * elements_per_core
        end_idx: i32 = start_idx + elements_per_core
        if block_idx == used_cores - 1:
            end_idx = total_out
        loop_count: i32 = end_idx - start_idx
        for idx in range(loop_count):
            linear_idx: i32 = start_idx + idx
            j: i32 = linear_idx % out_w
            i_val: i32 = (linear_idx // out_w) % out_h
            c: i32 = (linear_idx // (out_h * out_w)) % C
            b: i32 = linear_idx // (out_h * out_w * C)
            start_h: i32 = i_val * stride - padding
            start_w: i32 = j * stride - padding
            sum_val: mut[f32] = 0.0
            area: i32 = kernel_size * kernel_size
            for kh in range(kernel_size):
                for kw in range(kernel_size):
                    in_h: i32 = start_h + kh
                    in_w: i32 = start_w + kw
                    if in_h >= 0 and in_h < H and in_w >= 0 and in_w < W:
                        offset: i32 = b * (C * H * W) + c * (H * W) + in_h * W + in_w
                        val: f16 = x[[offset]]
                        sum_val += f32(val)
            avg_val: f32 = sum_val / f32(area)
            out_offset: i32 = b * (C * out_h * out_w) + c * (out_h * out_w) + i_val * out_w + j
            z[[out_offset]] = f16(avg_val)

KERNEL = aikg_kernelbench_45_average_pooling_2d_custom
