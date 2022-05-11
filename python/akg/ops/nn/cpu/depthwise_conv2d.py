# Copyright 2022 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""operator dsl function: depthwise_conv2d"""
from bdb import set_trace
import akg.topi as topi
from akg.topi.util import get_const_tuple
import akg.tvm as tvm
import akg.utils as utils


def _get_channel_inners(ic_in, oc_in, in_channel, out_channel, target_str):
    """a simple tiling to definite input/output channels' inner axes"""

    if ic_in != -1 and oc_in != -1:
        return ic_in, oc_in

    simd_size = 8
    if "skylake-avx512" in target_str:
        simd_size = 16
    elif "core-avx2" in target_str:
        simd_size = 8

    oc_in = 1
    for inner in range(simd_size, 0, -1):
        if out_channel % inner == 0:
            oc_in = inner
            break

    ic_in = 1
    for inner in range(simd_size, 0, -1):
        if in_channel % inner == 0:
            ic_in = inner
            break

    return ic_in, oc_in


def _pack_data(data, weight, ic_inner, oc_inner):
    n, _, ih, iw = get_const_tuple(data.shape)
    oc, ic, kh, kw = get_const_tuple(weight.shape)

    ic_outer = ic // ic_inner
    oc_outer = oc // oc_inner

    data = tvm.compute(
        (n, ic_outer, ih, iw, ic_inner),
        lambda bs, c, h, w, vc: data[bs, c * ic_inner + vc, h, w],
        name="packed_data",
    )

    weight = tvm.compute(
        (oc_outer, ic_outer, kh, kw, ic_inner, oc_inner),
        lambda occ, icc, k_h, k_w, icb, ocb: weight[occ *
                                                    oc_inner + ocb, icc * ic_inner + icb, k_h, k_w],
        name="packed_weight",
    )

    return data, weight


def unpack_nchwc_to_nchw(packed_out, out_dtype):

    n, oc_outer, oh, ow, oc_inner = get_const_tuple(packed_out.shape)

    idxmod = tvm.indexmod
    idxdiv = tvm.indexdiv

    oshape = (n, oc_outer * oc_inner, oh, ow)
    unpacked_out = tvm.compute(
        oshape,
        lambda n, c, h, w: packed_out[n, idxdiv(c, oc_inner), h, w, idxmod(c, oc_inner)].astype(
            out_dtype
        ),
        name="output_nchw",
    )
    return unpacked_out


def depthwise_conv2d_nchwc(data, weight, stride=[1, 1], pad=[0, 0, 0, 0], dilation=[1, 1],
                out_dtype="float32", output_layout="NCHWc", c_inners=[-1, -1], target="llvm"):
    """Depthwise Conv2D impl for NCHW/NCHWc layout. 
    We use direct algorithm so that algo-inner layout is NCHWc.
    Func "conv2d_nchw" also support NCHWc format directly.
    We only support channel_multiplier=1 cases.
    """
    if len(data.shape) == 4:
        # data layout = NCHW
        batch, in_channel, i_h, i_w = get_const_tuple(data.shape)
        out_channel, channel_multiplier, k_h, k_w = get_const_tuple(weight.shape)
    else:
        # data layout = NCHWc
        batch, ic_outer, i_h, i_w, ic_inner = get_const_tuple(data.shape)
        oc_outer, cm_outer, k_h, k_w, cm_inner, oc_inner = get_const_tuple(
            weight.shape)
        channel_multiplier = cm_outer * cm_inner
        in_channel = ic_outer * ic_inner
        out_channel = oc_outer * oc_inner
        assert channel_multiplier * in_channel ==  out_channel
    
    assert channel_multiplier == 1

    pad_top, pad_bottom, pad_left, pad_right = pad
    s_h, s_w = stride
    d_h, d_w = dilation
    k_h_d = (k_h - 1) * d_h + 1
    k_w_d = (k_w - 1) * d_w + 1
    o_h = (i_h + pad_top + pad_bottom - k_h_d) // s_h + 1
    o_w = (i_w + pad_left + pad_right - k_w_d) // s_w + 1

    if len(data.shape) == 4:
        # layout transform: NCHW -> NCHWc
        ic_inner, oc_inner = _get_channel_inners(c_inners[0], c_inners[1],
                                                 in_channel, out_channel, target)
        ic_outer = in_channel // ic_inner
        oc_outer = out_channel // oc_inner
        data, weight = _pack_data(data, weight, ic_inner, oc_inner)

    out_shape = (batch, oc_outer, o_h, o_w, oc_inner)

    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        data_pad = data
    else:
        data_pad = topi.nn.pad(data, [0, 0, pad_top, pad_left, 0], [
                               0, 0, pad_bottom, pad_right, 0], 0.0,)

    kh = tvm.reduce_axis((0, k_h), name="kh")
    kw = tvm.reduce_axis((0, k_w), name="kw")

    idxdiv = tvm.indexdiv
    idxmod = tvm.indexmod

    out = tvm.compute(out_shape,
                      lambda batch, oc_out, oh, ow, oc_in: tvm.sum(
                          data_pad[batch,
                                   idxdiv(idxdiv(oc_out * oc_inner + oc_in, channel_multiplier), ic_inner),
                                   oh * s_h + kh * d_h,
                                   ow * s_w + kw * d_w,
                                   idxmod(idxdiv(oc_out * oc_inner + oc_in, channel_multiplier), ic_inner),
                                   ].astype(out_dtype) *
                          weight[oc_out,
                                 0,
                                 kh,
                                 kw,
                                 0,
                                 oc_in,
                                 ].astype(out_dtype),
                          axis=[kh, kw]),
                      name="depthwise_conv2d_nchwc")

    if output_layout == "NCHW":
        out = unpack_nchwc_to_nchw(out, out_dtype)

    return out
