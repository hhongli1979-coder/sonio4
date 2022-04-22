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

"""operator dsl function: conv2d"""
from bdb import set_trace
import akg.topi as topi
import akg.tvm as tvm
import akg.utils as utils


def Conv2D_NCHWc(data, weight, stride=[1, 1], pad=[0, 0, 0, 0], dilation=[1, 1], out_dtype="float32", target=utils.LLVM):
    """Conv2D impl for NCHWc layout."""
    if target != utils.LLVM:
        raise RuntimeError("the target %s is not supported!" % target)
    batch, ic_outer, i_h, i_w, ic_inner = data.shape
    oc_outer, ic_outer, k_h, k_w, _, oc_inner = weight.shape
    in_channel = ic_outer * ic_inner
    pad_top, pad_bottom, pad_left, pad_right = pad
    s_h, s_w = stride
    d_h, d_w = dilation
    k_h_d = (k_h - 1) * d_h + 1
    k_w_d = (k_w - 1) * d_w + 1
    o_h = (i_h + pad_top + pad_bottom - k_h_d) // s_h + 1
    o_w = (i_w + pad_left + pad_right - k_w_d) // s_w + 1
    out_shape = (batch, oc_outer, o_h, o_w, oc_inner)

    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        data_pad = data
    else:
        data_pad = topi.nn.pad(data, [0, 0, pad_top, pad_left, 0], [
                               0, 0, pad_bottom, pad_right, 0], 0.0,)

    ic = tvm.reduce_axis((0, in_channel), name="ic")
    kh = tvm.reduce_axis((0, k_h), name="kh")
    kw = tvm.reduce_axis((0, k_w), name="kw")

    idxdiv = tvm.indexdiv
    idxmod = tvm.indexmod

    out = tvm.compute(out_shape,
                      lambda batch, oc_out, oh, ow, oc_in: tvm.sum(
                          data_pad[batch,
                                   idxdiv(ic, ic_inner),
                                   oh * s_h + kh * d_h,
                                   ow * s_w + kw * d_w,
                                   idxmod(ic, ic_inner)
                                   ].astype(out_dtype) *
                          weight[oc_out,
                                 idxdiv(ic, ic_inner),
                                 kh,
                                 kw,
                                 idxmod(ic, ic_inner),
                                 oc_in,
                                 ].astype(out_dtype),
                          axis=[ic, kh, kw]),
                      name="conv2d_nchwc")
    return out
