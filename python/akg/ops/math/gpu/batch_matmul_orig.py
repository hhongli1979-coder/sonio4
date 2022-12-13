# Copyright 2020-2021 Huawei Technologies Co., Ltd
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

"""operator dsl function: batch_matmul"""
import numpy as np
import akg.topi as topi
import akg.tvm as tvm
import akg.utils as utils
from .matmul_utils import auto_out_transpose


def batch_matmul(data1, data2, attrs):
    if len(data1.shape) == 4:
        res = batch_matmul_4d(data1, data2, attrs)
    elif len(data1.shape) == 2:
        res = batch_matmul_2d(data1, data2, attrs)
    else:
        res = batch_matmul_3d(data1, data2, attrs)
    return res


def auto_in_transpose(data, layout="NHDT"):
    layout_int = layout.replace('N', '0').replace(
        'H', '1').replace('D', '2').replace('T', '3')
    layout_list = list(layout_int)
    layout_axis = np.argsort(layout_list)
    data = topi.transpose(data, axes=tuple(layout_axis))
    return data


def batch_matmul_func(input1, input2, output):
    ib = tvm.ir_builder.create()
    input1_shape = list(input1.shape)
    input2_shape = list(input2.shape)
    
    m_axis = int(input1_shape[-2])
    n_axis = int(input2_shape[-2])
    k_axis = int(input1_shape[-1])
    with ib.for_range_n(input1_shape[:-2], "b1_i") as i:
        with ib.for_range_n(input2_shape[:-2], "b2_i") as j:
            with ib.for_range(0, m_axis, "i_m") as i_m:
                with ib.for_range(0, n_axis, "i_n") as i_n:
                    output_args = i + [i_m, i_n]
                    ib.store(output, output_args, 0.0)
                    with ib.for_range(0, k_axis, "reduce_axis") as reduce_axis:
                        ib.scope_attr([tvm.api.iter_var_api((0, k_axis), "reduce_axis", 2)], "reduce_update", "")
                        load_input1 = ib.load(input1, i + [i_m, reduce_axis])
                        load_input2 = ib.load(input2, j + [i_n, reduce_axis])
                        load_output = ib.load(output, output_args)
                        ib.store(output, output_args , load_output + load_input1 * load_input2)
    return ib.get()


def batch_matmul_3d(data1, data2, attrs):
    bias, out_dtype, layout1, layout2, layout_out = attrs
    if layout1 != "NHDT":
        layout1 = layout1[1:]
        data1 = auto_in_transpose(data1, layout1)
    if layout2 != "NHDT":
        layout2 = layout2[1:]
        data2 = auto_in_transpose(data2, layout2)
    
    m_b, m, _ = data1.shape
    n_b, n, _ = data2.shape
    if int(m_b) != int(n_b):            
        output_shape = [m_b, m, n]
        output_name = 'matmul_compute'
        output_buf = tvm.decl_buffer(output_shape, out_dtype, output_name)
        return tvm.extern([output_shape], [data1, data2],
                          lambda ins, outs: batch_matmul_func(ins[0], ins[1], outs[0]),
                          name=output_name, dtype=out_dtype, out_buffers=[output_buf])
    else:
        res = topi.nn.batch_matmul(data1, data2)
    if bias is not None:
        res = topi.add(res, bias)

    if layout_out != "NHDT":
        res = auto_out_transpose(res, layout_out)
    return res


def batch_matmul_4d(data1, data2, attrs):
    bias, out_dtype, layout1, layout2, layout_out = attrs
    if layout1 != "NHDT":
        data1 = auto_in_transpose(data1, layout1)
    if layout2 != "NHDT":
        data2 = auto_in_transpose(data2, layout2)

    m_b1, m_b2, m, k = data1.shape
    n_b1, n_b2, n, k = data2.shape
    reduce_axis = tvm.reduce_axis((0, k), name='reduce_axis')
    if int(m_b1) != int(n_b1) or int(m_b2) != int(n_b2):            
        output_shape = [m_b1, m_b2, m, n]
        output_name = 'matmul_compute'
        output_buf = tvm.decl_buffer(output_shape, out_dtype, output_name)
        return tvm.extern([output_shape], [data1, data2],
                          lambda ins, outs: batch_matmul_func(ins[0], ins[1], outs[0]),
                          name=output_name, dtype=out_dtype, out_buffers=[output_buf])
    else:
        res = tvm.compute((m_b1, m_b2, m, n), lambda i_b1, i_b2, i_m, i_n: tvm.sum(
                data1[i_b1, i_b2, i_m, reduce_axis] * data2[i_b1, i_b2, i_n, reduce_axis],
                axis=reduce_axis), name='matmul_compute')
    if bias is not None:
        res = topi.add(res, bias)
    if layout_out != "NHDT":
        res = auto_out_transpose(res, layout_out)
    return res


def batch_matmul_2d(data1, data2, attrs):
    bias, _, layout1, layout2, layout_out = attrs
    if layout1 != "NHDT":
        layout1 = layout1[2:]
        data1 = auto_in_transpose(data1, layout1)
    if layout2 != "NHDT":
        layout2 = layout2[2:]
        data2 = auto_in_transpose(data2, layout2)

    m, k = data1.shape
    n, k = data2.shape
    reduce_axis = tvm.reduce_axis((0, k), name='reduce_axis')
    res = tvm.compute((m, n), lambda i_m, i_n: tvm.sum(data1[i_m, reduce_axis] *
                                                       data2[i_n, reduce_axis],
                                                       axis=reduce_axis), name='matmul_compute')
    if bias is not None:
        res = topi.add(res, bias)
    if layout_out != "NHDT":
        res = auto_out_transpose(res, layout_out)
    return res
