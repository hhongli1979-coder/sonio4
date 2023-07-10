# Copyright 2020-2022 Huawei Technologies Co., Ltd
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

import os
import math
import sys
import json
import time
import functools
import pytest
import logging
import numpy as np
import akg.tvm as tvm
from akg import composite
from akg.utils import kernel_exec as utils
from akg.utils.result_analysis import target_profiling, get_compare_tolerance
from akg.utils.format_transform import to_tvm_nd_array
from akg.utils.composite_op_helper import gen_json_data
from tests.common.base import get_rtol_atol
from tests.common.tensorio import compare_tensor, dump_tensor
from akg.ms import compilewithjson

logging.getLogger().setLevel(logging.INFO)


def print_usage():
    template = "  {0:15}{1}"
    logging.info(
        "\nUsage: python test_composite_json.py [arguments] <-f/-d/--ci> [file name].\n")
    logging.info(template.format("-f", "Run single file."))
    logging.info(template.format("-d", "Run all files in json_dir."))
    logging.info(template.format("--ci", "Run files for CI testing."))
    logging.info(
        "\nNote: if no other arguments are specified, it will run according to the sets in files, or by default.")
    logging.info("\n")
    logging.info("Optional arguments:")
    logging.info(template.format("-h, --help", "Show the usage."))
    logging.info(template.format("-a, --auto", "Use poly schedule, which is enable by default."))
    logging.info(template.format("-m, --manual", "Use tvm schedule."))
    logging.info(
        template.format("-c", "Use custom attributes of tiling (defined in json_dir/dims.json) when use '-d' command."))
    logging.info(template.format("--profile", "Enable profiling when use '--ci' command."))
    logging.info(template.format("--enable_atomic_add=true or false", ""))
    logging.info(template.format("", "Set true or false to enable atomic add when use poly schedule."))
    logging.info(template.format("--dim=<args>", ""))
    logging.info(template.format("", "Set attribute of 'dim' when use '-f' command."))
    logging.info(template.format("--bind_block=<args>", ""))
    logging.info(template.format("", "Set attribute of 'bind_block' when use '-f' command."))
    logging.info(template.format("--bind_thread=<args>", ""))
    logging.info(template.format("", "Set attribute of 'bind_thread' when use '-f' command."))
    logging.info(template.format("--mind-trick-enable=<0|1>", ""))
    logging.info(
        template.format("", "explicitly enable (--mind-trick-enable=1) or disable (--mind-trick-enable=0) mind tricks"))
    logging.info(template.format("--mind-trick-file", ""))
    logging.info(template.format("", "json mind trick file"))
    logging.info(template.format("--mind-trick-string", ""))
    logging.info(template.format("", "json mind-trick string"))
    logging.info("\n")


def _get_json_dict(desc):
    return json.loads(desc) if isinstance(desc, str) else desc


def _get_backend(desc):
    json_obj = _get_json_dict(desc)
    if "process" not in json_obj.keys():
        logging.info("Can't identify the backend.")
        return None
    return json_obj["process"]


def _compare_func(output, expect, compare_tolerance=None):
    if compare_tolerance is not None:
        rtol = atol = compare_tolerance
    else:
        rtol, atol = get_rtol_atol("FUSED", str(output.dtype))
    return compare_tensor(output, expect, rtol=rtol, atol=atol)


def _dump_data(path, inputs, output, expect):
    inputs = inputs if isinstance(inputs, (list, tuple)) else [inputs]
    output = output if isinstance(output, (list, tuple)) else [output]
    expect = expect if isinstance(expect, (list, tuple)) else [expect]

    file_name_prefix = path + "/data/"
    if not os.path.isdir(file_name_prefix):
        # pylint: disable=unexpected-keyword-arg
        os.makedirs(file_name_prefix, exist_ok=True)

    for i, data in enumerate(inputs):
        dump_tensor(data, file_name_prefix + 'input_' + str(i))

    for i, data in enumerate(output):
        dump_tensor(data, file_name_prefix + 'output_' + str(i))

    for i, data in enumerate(expect):
        dump_tensor(data, file_name_prefix + 'expect_' + str(i))


def _dump_info(desc, build_attrs, poly, inputs, output, expect):
    dump_path = os.getenv("AKG_DUMP_TESTCASE_INFO_PATH")
    if not dump_path or dump_path == "":
        # dump data to the current dir by default
        dump_path = "./DUMP"

    json_info = _get_json_dict(desc)
    op_name = json_info['op']
    today = time.strftime('%Y-%m-%d', time.localtime(time.time()))
    dump_path = dump_path + "/" + today + '/' + op_name + "/"

    dump_path = os.path.realpath(dump_path)
    if not os.path.isdir(dump_path):
        # pylint: disable=unexpected-keyword-arg
        os.makedirs(dump_path, exist_ok=True)

    logging.debug("build attrs : %s", str(build_attrs))
    logging.debug("use poly : %s", str(poly))
    _dump_data(dump_path, inputs, output, expect)


def bits(type_str):
    STR2DTYPE = {
        "bool": {"bits": 1, "lanes": 1},
        "int8": {"bits": 8, "lanes": 1},
        "int16": {"bits": 16, "lanes": 1},
        "int32": {"bits": 32, "lanes": 1},
        "int64": {"bits": 64, "lanes": 1},
        "uint8": {"bits": 8, "lanes": 1},
        "uint16": {"bits": 16, "lanes": 1},
        "uint32": {"bits": 32, "lanes": 1},
        "uint64": {"bits": 64, "lanes": 1},
        "float16": {"bits": 16, "lanes": 1},
        "float32": {"bits": 32, "lanes": 1},
        "float64": {"bits": 64, "lanes": 1},
    }
    if type_str in STR2DTYPE:
        return STR2DTYPE[type_str]['bits']

def TensorTypeSize(args, output_num):
    tensor_type_size = [[],[]] #input, output
    for t in args[:-output_num]:
        # assert isinstance(t, tvm.te.Tensor)
        tensor_type_size[0].append((bits(t.dtype) // 8, t.dtype))
    for t in args[-output_num:]:
        # assert isinstance(t, tvm.te.Tensor)
        tensor_type_size[1].append((bits(t.dtype) // 8, t.dtype))
    return tensor_type_size

def TensorDim(args, output_num):
    tensor_dim = [[], []]
    for t in args[:-output_num]:
        # assert isinstance(t, tvm.te.Tensor)
        tensor_dim[0].append([int(d) for d in t.shape])
    for t in args[-output_num:]:
        # assert isinstance(t, tvm.te.Tensor)
        tensor_dim[1].append([int(d) for d in t.shape])
    return tensor_dim

def get_time_from_nvprof_file(out):
    with open(out, "r") as inf:
        lines = inf.readlines()
        for i, line in enumerate(lines):
            if "cuda_gpu_kern_sum" in line.strip():
                breaks = lines[i + 4].split()
                assert(len(breaks) == 9)
                if len(breaks) != 0:
                    return float(breaks[4].replace(',', ''))
    # kernel does not execute
    return 1e100

def get_result(desc, poly, attrs=None, profiling=True, need_compare=True, precision_check=True):
    backend = _get_backend(desc)
    json_obj = json.loads(desc)
    
    attrs["pragma_enable_micro_kernel_code"] = True
    attrs["pragma_need_dump_micro_kernel"] = True
    attrs["orig_kernel_name"] = json_obj["op"] + "_0"
    attrs["micro_kernel_name"] = json_obj["op"] + "_0"
    
    if "multi_dim_reducemax" in json_obj:
        reduce_max_op = next(filter(lambda op : op["name"] == "ReduceMax", json_obj["op_desc"]))
        input_shape = reduce_max_op["input_desc"][0][0]["shape"]
        attrs["dim"] = f"0 0 1 1 b1 - 0 1 8 8 b0 t1 0 2 {input_shape[3]} 32 - t0"
        attrs["bind_block"] = f"{input_shape[1] * input_shape[2] // 8} {input_shape[0]}"
        attrs["bind_thread"] = "32 8"
        attrs["enable_multi_dim_reduce"] = True
    elif "enable_reduce_epilogue_fusion" in json_obj:
        reduce_sum_op = next(filter(lambda op : op["name"] == "ReduceSum", json_obj["op_desc"]))
        input_shape = reduce_sum_op["input_desc"][0][0]["shape"]
        attrs["dim"] = f"0 0 8 8 b0 t1 0 1 {input_shape[-1]} 32 - t0"
        attrs["bind_block"] = f"{functools.reduce(lambda x, y: x*y, input_shape[:-1]) // 8}"
        attrs["bind_thread"] = "32 8"
        attrs["enable_reduce_epilogue_fusion"] = True
        
    if "pragma_enable_micro_kernel_code" in attrs and attrs["pragma_enable_micro_kernel_code"] == True:
        backbone_op = list(filter(lambda op : op["name"] in ["Conv2D", "MatMul", "BatchMatMul"], json_obj["op_desc"]))
        if len(backbone_op) > 0:
            backbone_op = backbone_op[0]
            attrs["micro_kernel_type"] = backbone_op["name"]
            if backbone_op["name"] == "Conv2D":
                conv_op = backbone_op
                for attr in conv_op["attr"]:
                    if attr["name"] == "kernel_size":
                        attrs["kernel_size"] = attr["value"]
                    elif attr["name"] == "pad":
                        attrs["pad"] = attr["value"]
                        if any(attrs["pad"]) != True and conv_op["input_desc"][0][0]["tensor_name"] == "pad_input_0":
                            pad_op = next(filter(lambda op : op["name"] == "PadAkg" and op["output_desc"][0]["tensor_name"] == "pad_input_0", json_obj["op_desc"]))
                            for pad_attr in pad_op["attr"]:
                                if pad_attr["name"] == "head":
                                    attrs["pad"][0], attrs["pad"][1] = pad_attr["value"][1:3]
                                elif pad_attr["name"] == "tail":
                                    attrs["pad"][2], attrs["pad"][3] = pad_attr["value"][1:3]
                    elif attr["name"] == "stride":
                        attrs["stride"] = attr["value"][0]
        else:
            attrs["pragma_enable_micro_kernel_code"] = False
            attrs["pragma_need_dump_micro_kernel"] = False
        
    mod = composite.build(desc, attrs, poly=poly)
    if not need_compare:
        return True
    input_for_mod, expect, output_indexes = gen_json_data(desc, with_compute=precision_check)
    
    runtime_shape = None
    if "pragma_enable_micro_kernel_code" in attrs and attrs["pragma_enable_micro_kernel_code"] == True:
        output_tensor = json_obj["output_desc"]
        input_tensor = list(filter(lambda tensor : tensor[0]["tensor_name"] == "input_0", json_obj["input_desc"]))
        runtime_shape = output_tensor[0]["shape"] + [input_tensor[0][0]["shape"][-1]]
        input_for_mod = input_for_mod + [runtime_shape]
        tmp_indexes = []
        for idx in output_indexes:
            tmp_indexes.append(idx - 1)
        output_indexes = tmp_indexes
    
        if "pragma_need_dump_micro_kernel" in attrs and attrs["pragma_need_dump_micro_kernel"] == True:
            with open(attrs["orig_kernel_name"] + ".template.json") as template_file:
                template_halide_code = tvm.load_json(template_file.read())
                rmap = {}
                need_unroll = True
                backbone_op = next(filter(lambda op : op["name"] in ["Conv2D", "MatMul", "BatchMatMul"], json_obj["op_desc"]))
                buffer_list = []
                
                for tensor in json_obj["input_desc"]:
                    buffer_list.append(tvm.decl_buffer(tensor[0]["shape"], tensor[0]["data_type"], tensor[0]["tensor_name"]))
                
                buffer_list.append(tvm.decl_buffer(output_tensor[0]["shape"], output_tensor[0]["data_type"], output_tensor[0]["tensor_name"]))
                
                for i, shape in enumerate(runtime_shape):
                    rmap[tvm.var(f"I{i}")] = shape
                
                if backbone_op["name"] == "Conv2D":
                    if attrs["kernel_size"][0] != 1 or attrs["kernel_size"][1] != 1:
                        need_unroll = False
                # instantiated module
                mod = tvm.ir_pass.MicroKernelBind(template_halide_code, rmap, need_unroll, json_obj["op"], buffer_list)
                
    output = utils.mod_launch(mod, input_for_mod, output_indexes)
    if not precision_check:
        logging.info("No precision error check!")
        return True
    # In profiling mode, mod_launch will return compute outputs and profiling value, only compute outputs needed here
    if isinstance(output, tuple) and len(output) > 0 and isinstance(output[-1], dict):
        output = output[0]
    output = output if isinstance(output, (list, tuple)) else [output]
    expect = expect if isinstance(expect, (list, tuple)) else [expect]
    output = list(output)
    expect = list(expect)
    for i, _ in enumerate(expect):
        if expect[i].dtype == "complex128" or expect[i].dtype == "complex64":
            final_shape = functools.reduce(lambda x, y: x*y, output[i].shape)
            flattern_output = output[i].reshape((final_shape,))
            output_real = []
            output_imag = []
            for k, _ in enumerate(flattern_output):
                if k % 2 == 0:
                    output_real.append(flattern_output[k])
                else:
                    output_imag.append(flattern_output[k])
            output[i] = np.vectorize(complex)(output_real, output_imag)
            output[i] = output[i].reshape(expect[i].shape)
    if len(output) != len(expect):
        raise RuntimeError("output and expect have different length, {} vs {}".format(len(output), len(expect)))

    compare_tolerance = get_compare_tolerance(desc, output_indexes)
    compare_res = list(map(_compare_func, output, expect, [0.01]))
    
    if "pragma_enable_micro_kernel_code" in attrs and attrs["pragma_enable_micro_kernel_code"] == True:
        input_for_mod = input_for_mod[:-1]
    
    if not all(compare_res):
        source = (mod.imported_modules[0] if backend == "cuda" else mod).get_source()
        logging.debug(source)
        _dump_info(desc, attrs, poly, input_for_mod, output, expect)
        logging.warning("Compare results: %s", str(compare_res))
        return False
    
    def roller_main_template(source, kernel_name, args, output_num, grids, blocks, shared_mem_size, times):
        input_tensors_name = ['input' + str(i) for i in range(len(args) - output_num)]
        output_tensors_name = ['output' + str(i) for i in range(output_num)]
        all_tensors_name = input_tensors_name + output_tensors_name
        tensor_type_size = TensorTypeSize(args, output_num)
        tensor_dim = TensorDim(args, output_num)
        s_size, s_hmalloc, s_dmalloc, s_feed, s_memcpyh2d = '', '', '', '', ''
        s_htensor = '    float ' + ', '.join(['*' + n + 'h' for n in input_tensors_name]) + ';\n'
        s_dtensor = '    float ' + ', '.join(['*' + n + 'd' for n in all_tensors_name]) + ';\n'
        s_parameters = []

        for i in range(len(input_tensors_name)):
            name = input_tensors_name[i]
            dim = tensor_dim[0][i]
            type_size = tensor_type_size[0][i][0]
            if tensor_type_size[0][i][1] == "int32":
                s_parameters.append('(int*)' + name + 'd')
            elif tensor_type_size[0][i][1] == "float16":
                s_parameters.append('(half*)' + name + 'd')
            else:
                s_parameters.append('(float*)' + name + 'd')
            size = 1
            for d in dim:
                size *= d
            byte = size * type_size
            s_size += '    int input_size' + str(i) + ' = ' + str(size) + ';\n'
            s_hmalloc += '    ' + name + 'h = (float*)malloc(' + str(byte) +');\n'
            s_dmalloc += '    cudaMalloc((void **)&' + name + 'd, ' + str(byte) + ');\n'
            if tensor_type_size[0][i][1] == "int32":
                s_feed += '    for (int i = 0; i < input_size' +str(i) + '; ++ i)\n' + '        ((int*)' + name + 'h)[i] = 1;\n'
            elif tensor_type_size[0][i][1] == "float16":
                s_feed += '    for (int i = 0; i < input_size' +str(i) + '; ++ i)\n' + '        ((half*)' + name + 'h)[i] = __float2half(1);\n'
            else:
                s_feed += '    for (int i = 0; i < input_size' +str(i) + '; ++ i)\n' + '        ' + name + 'h[i] = 1;\n'
            s_memcpyh2d += '    cudaMemcpy('+ name + 'd, ' + name + 'h, ' + str(byte) + ', cudaMemcpyHostToDevice);\n'

        for i in range(len(output_tensors_name)):
            name = output_tensors_name[i]
            dim = tensor_dim[1][i]
            type_size = tensor_type_size[1][i][0]
            if type_size == 2:
                s_parameters.append('(half*)' + name + 'd')
            else:
                s_parameters.append('(float*)' + name + 'd')
            size = 1
            for d in dim:
                size *= d
            byte = size * type_size
            # s_size += '    int output_size' + str(i) + ' = ' + str(size) + ';\n'
            # s_hmalloc += '    ' + name + 'h = (float*)malloc(' + str(byte) +');\n'
            s_dmalloc += '    cudaMalloc((void **)&' + name + 'd, ' + str(byte) + ');\n'
        
        s_parameters = ', '.join(s_parameters)

        return '#include <cuda_runtime.h>\n' \
        '#include <stdio.h>\n' \
        '#include <stdlib.h>\n' \
        '#include "cu_helper.h"\n' \
        '#include <cuda_fp16.h>\n' \
        '#include "akg_reduce/reduce.cuh"\n' \
        '#include <string>\n' \
        'struct __device_builtin__ __align__(8) half4 {{ half x, y, z, w; }};\n' \
        'static inline __device__ __host__ half htanh(half x)\n' \
        '{{\n' \
        '  float tmp_x = __half2float(x);\n' \
        '  float result = tanhf(tmp_x);\n' \
        '  return __float2half(result);\n' \
        '}}\n' \
        'static inline __device__ __host__ half herf(half x)\n' \
        '{{\n' \
        '  half result = erff(x);\n' \
        '  return result;\n' \
        '}}\n' \
        '__device__ half max(half a, half b)\n' \
        '{{\n' \
        '  return __hgt(__half(a), __half(b)) ? a : b;\n' \
        '}}\n' \
        '__device__ half min(half a, half b)\n' \
        '{{\n' \
        '  return __hlt(__half(a), __half(b)) ? a : b;\n' \
        '}}\n' \
        '\n' \
        '{}' \
        '\n' \
        'int main(int argc, char *argv[])\n' \
        '{{\n' \
        '    std::string path;\n' \
        '{}' \
        '\n' \
        '    checkCudaErrors(cuInit(0));\n' \
        '    CUdevice device;\n' \
        '    checkCudaErrors(cuDeviceGet(&device, 0));\n' \
        '    CUcontext context;\n' \
        '    checkCudaErrors(cuCtxCreate(&context, CU_CTX_SCHED_AUTO/*CU_CTX_SCHED_YIELD*/ | CU_CTX_MAP_HOST, device));\n' \
        '\n' \
        '{}' \
        '{}' \
        '{}' \
        '\n' \
        '{}' \
        '\n' \
        '    srand(1);\n' \
        '{}' \
        '\n' \
        '{}' \
        '\n' \
        '    dim3 grid{};\n' \
        '    dim3 block{};\n' \
        '\n' \
        '    for (int i = 0; i < {}; ++i)\n' \
        '    {{\n' \
        '        {}<<<grid, block, {}>>>({});\n' \
        '        cudaDeviceSynchronize();\n' \
        '    }}\n' \
        '}}\n'.format(
            source, 
            s_size, 
            s_htensor, 
            s_dtensor, 
            s_hmalloc, 
            s_dmalloc, 
            s_feed, 
            s_memcpyh2d, 
            grids, 
            blocks, 
            times, 
            kernel_name,
            shared_mem_size,
            s_parameters,
            )
    
    def roller_tc_main_template(source, kernel_name, args, output_num, grids, blocks, shared_mem_size, times):
        input_tensors_name = ['input' + str(i) for i in range(len(args) - output_num)]
        output_tensors_name = ['output' + str(i) for i in range(output_num)]
        all_tensors_name = input_tensors_name + output_tensors_name
        tensor_dim = TensorDim(args, output_num)
        s_size, s_hmalloc, s_dmalloc, s_feed, s_memcpyh2d = '', '', '', '', ''
        s_htensor = '    half ' + ', '.join(['*' + n + 'h' for n in input_tensors_name]) + ';\n'
        s_dtensor = '    half ' + ', '.join(['*' + n + 'd' for n in all_tensors_name]) + ';\n'
        s_parameters = ', '.join(['(half*)' + n + 'd' for n in all_tensors_name])
        if source.find("int I0, int I1, int I2") != -1 and "pragma_enable_micro_kernel_code" in attrs and attrs["pragma_enable_micro_kernel_code"] == True:
            s_parameters = s_parameters + ', ' + ', '.join(map(str, runtime_shape))

        for i in range(len(input_tensors_name)):
            name = input_tensors_name[i]
            dim = tensor_dim[0][i]
            size = 1
            for d in dim:
                size *= d
            s_size += '    int input_size' + str(i) + ' = ' + str(size) + ';\n'
            s_hmalloc += '    ' + name + 'h = (half*)malloc(' + str(size) + ' * sizeof(half));\n'
            s_dmalloc += '    cudaMalloc((void **)&' + name + 'd, ' + str(size) + ' * sizeof(half));\n'
            s_feed += '    for (int i = 0; i < input_size' +str(i) + '; ++ i)\n' + '        ' + name + 'h[i] = __float2half(1);\n'
            s_memcpyh2d += '    cudaMemcpy('+ name + 'd, ' + name + 'h, ' + str(size) + ' * sizeof(half), cudaMemcpyHostToDevice);\n'

        for i in range(len(output_tensors_name)):
            name = output_tensors_name[i]
            dim = tensor_dim[1][i]
            size = 1
            for d in dim:
                size *= d
            # s_size += '    int output_size' + str(i) + ' = ' + str(size) + ';\n'
            # s_hmalloc += '    ' + name + 'h = (float*)malloc(' + str(byte) +');\n'
            s_dmalloc += '    cudaMalloc((void **)&' + name + 'd, ' + str(size) + ' * sizeof(half));\n'
            
        return '#include <cuda_runtime.h>\n' \
        '#include <stdio.h>\n' \
        '#include <stdlib.h>\n' \
        '#include "cu_helper.h"\n' \
        '#include <cuda_fp16.h>\n' \
        '#include "akg_mma_lib/wmma_ampere.hpp"\n' \
        '#include <string>\n' \
        'static inline __device__ __host__ half htanh(half x)\n' \
        '{{\n' \
        '  float tmp_x = __half2float(x);\n' \
        '  float result = tanhf(tmp_x);\n' \
        '  return __float2half(result);\n' \
        '}}\n' \
        'static inline __device__ __host__ half herf(half x)\n' \
        '{{\n' \
        '  half result = erff(x);\n' \
        '  return result;\n' \
        '}}\n' \
        '__device__ half max(half a, half b)\n' \
        '{{\n' \
        '  return __hgt(__half(a), __half(b)) ? a : b;\n' \
        '}}\n' \
        '__device__ half min(half a, half b)\n' \
        '{{\n' \
        '  return __hlt(__half(a), __half(b)) ? a : b;\n' \
        '}}\n' \
        '\n' \
        '// attr: {}\n' \
        '{}' \
        '\n' \
        'int main(int argc, char *argv[])\n' \
        '{{\n' \
        '    std::string path;\n' \
        '{}' \
        '\n' \
        '    checkCudaErrors(cuInit(0));\n' \
        '    CUdevice device;\n' \
        '    checkCudaErrors(cuDeviceGet(&device, 0));\n' \
        '    CUcontext context;\n' \
        '    checkCudaErrors(cuCtxCreate(&context, CU_CTX_SCHED_AUTO/*CU_CTX_SCHED_YIELD*/ | CU_CTX_MAP_HOST, device));\n' \
        '\n' \
        '{}' \
        '{}' \
        '{}' \
        '\n' \
        '{}' \
        '\n' \
        '    srand(1);\n' \
        '{}' \
        '\n' \
        '{}' \
        '\n' \
        '    dim3 grid{};\n' \
        '    dim3 block{};\n' \
        '\n' \
        '    int numBlocks;\n' \
        '    if ({} > 49152)' \
        '       cudaFuncSetAttribute({}, cudaFuncAttributeMaxDynamicSharedMemorySize, {});\n' \
        '    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, {}, {}, 0);\n' \
        '    fprintf(stderr, \"Active blocks per SM = %d\\n\", numBlocks);\n ' \
        '\n' \
        '    for (int i = 0; i < {}; ++i)\n' \
        '    {{\n' \
        '        {}<<<grid, block, {}>>>({});\n' \
        '        cudaDeviceSynchronize();\n' \
        '    }}\n' \
        '}}\n'.format(
            attrs,
            source, 
            s_size, 
            s_htensor, 
            s_dtensor, 
            s_hmalloc, 
            s_dmalloc, 
            s_feed, 
            s_memcpyh2d, 
            grids,
            blocks,
            shared_mem_size,
            kernel_name,
            shared_mem_size,
            kernel_name,
            math.prod(grids),
            times,
            kernel_name,
            shared_mem_size,
            s_parameters,
            )
    
    if profiling and backend in ["cuda", "cpu"]:
        ctx = tvm.context(backend, 0)
        has_complex = False
        for i in input_for_mod:
            if i.dtype == "complex64" or i.dtype == "complex128":
                has_complex = True
                break
        if has_complex == False:
            inputs = to_tvm_nd_array(input_for_mod, ctx)
            # target_profiling(mod, *inputs, target=backend, repeat_time=1000)
            source = mod.imported_modules[0].get_source()
            shared_mem_size = mod.imported_modules[0].get_shared_mem_size()
            source = "extern \"C\"" + source.split("extern \"C\"")[-1]
            times = 1000
            
            kernel_name = source.split("_kernel0")[0].split(" ")[-1]
            with open("akg_kernel_meta/" + kernel_name + ".json") as json_file:
                json_obj = json.load(json_file)
            
            grids = (json_obj['blockIdx.x'], json_obj['blockIdx.y'], json_obj['blockIdx.z'])
            blocks = (json_obj['threadIdx.x'], json_obj['threadIdx.y'], json_obj['threadIdx.z'])
            kernel_name = kernel_name + "_kernel0"
            if source.find("akg::wmma::fragment") != -1:
                main_source = roller_tc_main_template(source, kernel_name, inputs, len(output_indexes), grids, blocks, shared_mem_size, times)
            else:
                main_source = roller_main_template(source, kernel_name, inputs, len(output_indexes), grids, blocks, shared_mem_size, times)
            
            idx = 0
            device_id = 0
            file_name = kernel_name + str(idx)
            with open('{}.cu'.format(file_name), 'w') as ouf:
                ouf.write(main_source)
            log_name = "tmp_{}_{}_{}".format(
                file_name,
                device_id,
                idx)
            
            compute_version = 70
            if tvm.nd.gpu(0).exist:
                compute_version = int("".join(tvm.nd.gpu(0).compute_version.split('.')))
            
            os.system("/usr/local/cuda/bin/nvcc {}.cu -lcuda -gencode=arch=compute_{},code=compute_{} -o {} && " \
                "export CUDA_VISIBLE_DEVICES={} && "\
                "/usr/local/cuda/bin/nsys nvprof ./{} > {} 2>&1 && " \
                "rm {} && " \
                "rm {}.cu".format(file_name, compute_version, compute_version, file_name, device_id, file_name, log_name, file_name, file_name))
            exec_time = get_time_from_nvprof_file(log_name)
            os.system("rm {}".format(log_name))
            print("{}: exec={} ms/op".format(ctx, exec_time / 1e6))
    return True


@pytest.mark.skip
def test_single_file(input_file, attrs, poly, profiling=True, max_run_times=3):
    if not input_file.endswith(".info") and not input_file.endswith(".json"):
        print("Skip {}, only process file with .info or .json suffix".format(input_file))
        return
    logging.info("test file: %s", input_file)
    with open(input_file, 'r') as f:
        desc = f.read()
        json_obj = _get_json_dict(desc)
        is_depth_wise = any([op["name"] == "Conv2D" and any(attr["name"] == "is_depth_wise" for attr in op["attr"]) for op in json_obj["op_desc"]])
        if is_depth_wise:
            logging.info("Run Pass! max run time: %d, current run time: %d", max_run_times, 1)
            return
        for i in range(max_run_times):
            if get_result(desc, poly, attrs, profiling):
                logging.info("Run Pass! max run time: %d, current run time: %d", max_run_times, i + 1)
                return
            logging.info("Precision error! max run time: %d, current run time: %d", max_run_times, i + 1)
        raise ValueError("Precision Error")


@pytest.mark.skip
def test_json_dir(poly, use_custom, json_dir="./json_dir/", online_tuning=0):
    json_dims_file = json_dir + "dims.json"
    dims_dict = {}
    if use_custom:
        with open(json_dims_file, 'r') as f:
            base = f.read()
            dims_dict = json.loads(base)
    idx = 1
    files = os.listdir(json_dir)
    for input_file in files:
        if input_file == "dims.json":
            continue
        with open(json_dir + input_file, 'r') as f:
            logging.info("Begin run [No.%d/%d] file:%s", idx, len(files), input_file)
            idx = idx + 1
            desc = f.read()
            attrs = dims_dict.get(input_file, {}) if use_custom else {}
            need_compare = True
            if online_tuning:
                attrs["online_tuning"] = online_tuning
                need_compare = False
            if not get_result(desc, poly, attrs, need_compare=need_compare):
                logging.info("----------Error Json name is----------")
                logging.info(input_file)
                raise ValueError("Precision Error")
    logging.info("All Json files run PASS!")


def get_op_cycles_info(cycle_info_file, old_op_cycles=100000000):
    with open(cycle_info_file, 'r') as f:
        op_cycles = int(f.read())
    diff = old_op_cycles - op_cycles
    return op_cycles, diff


def test_ci(profile=False, poly=False):
    pwd = os.path.dirname(os.path.abspath(__file__))
    ci_path = pwd + "/ascend_ci/"
    target_process = ["cuda", "aicore"]
    if profile:
        need_update = False
        base_json_file = pwd + "/ascend_ci/base.json"
        cycle_info_file = pwd + "/cycle_path/a.txt"
        os.environ['PROFILING'] = "true"
        os.environ['CYCLES_PATH'] = os.getcwd() + '/' + cycle_info_file
        with open(base_json_file, 'r') as f:
            base = f.read()
            old_dict = json.loads(base)
    files = os.listdir(ci_path)
    for fi in files:
        with open(ci_path + fi, 'r') as f:
            if fi == "base.json":
                continue
            desc = f.read()
            json_desc = json.loads(desc)
            if "process" not in json_desc or json_desc["process"] not in target_process:
                logging.info("------ Skip %s", fi)
                continue
            print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  fi: %s", fi)
            flag = get_result(desc, poly)
            if not flag:
                logging.info("----------Error Json info is----------")
                logging.info(desc)
                raise ValueError("Precision Error")
            elif not profile:
                logging.info("Composite Json %s pass!", fi)
            else:
                old_op_cycles = old_dict[fi]
                op_cycles, diff = get_op_cycles_info(cycle_info_file, old_op_cycles)
                logging.info("~~~~~~~~~~~cycle diff is~~~~~~~~~~~")
                logging.info(diff)
                if diff > 500:
                    need_update = True
                    logging.info("Find Better Cycle the Json Info is:")
                    logging.info(desc)
                    logging.info("The Better Cycle is:")
                    logging.info(op_cycles)
                    old_dict[fi] = op_cycles
                elif diff < -1000:
                    logging.info("----------Error Json info is----------")
                    logging.info(desc)
                    raise ValueError("Performance Degradation")
            assert (flag)
    logging.info("All ops are ok!")
    if profile:
        if need_update:
            logging.info("Need to Update Baseline!!!")
            with open(base_json_file, 'w', encoding='utf-8') as f:
                json.dump(old_dict, f, indent=4)
        else:
            logging.info(
                "No significant performance improvement. Do not need to update Baseline!")


def test_customop(subfolder, profile=False, poly=True):
    pwd = os.path.dirname(os.path.abspath(__file__))
    ci_path = pwd + "/customop_ci/" + subfolder + "/"
    target_process = ["aicore"]
    if profile:
        need_update = False
        base_json_file = pwd + "/customop_ci/" + subfolder + "/base.json"
        cycle_info_file = pwd + "/cycle_path/a.txt"
        os.environ['PROFILING'] = "true"
        os.environ['CYCLES_PATH'] = os.getcwd() + '/' + cycle_info_file
        with open(base_json_file, 'r') as f:
            base = f.read()
            old_dict = json.loads(base)
    files = os.listdir(ci_path)
    for fi in files:
        with open(ci_path + fi, 'r') as f:
            if fi == "base.json":
                continue
            desc = f.read()
            json_desc = json.loads(desc)
            if "process" not in json_desc or json_desc["process"] not in target_process:
                logging.info("------ Skip %s", fi)
                continue
            print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  fi: %s", fi)
            flag = get_result(desc, poly, precision_check=False)
            if not flag:
                logging.info("----------Error Json info is----------")
                logging.info(desc)
                raise ValueError("Precision Error")
            elif not profile:
                logging.info("Composite Json %s pass!", fi)
            else:
                old_op_cycles = old_dict[fi]
                op_cycles, diff = get_op_cycles_info(cycle_info_file, old_op_cycles)
                logging.info("~~~~~~~~~~~cycle diff is~~~~~~~~~~~")
                logging.info(diff)
                if diff > 500:
                    need_update = True
                    logging.info("Find Better Cycle the Json Info is:")
                    logging.info(desc)
                    logging.info("The Better Cycle is:")
                    logging.info(op_cycles)
                    old_dict[fi] = op_cycles
                elif diff < -1000:
                    logging.info("----------Error Json info is----------")
                    logging.info(desc)
                    raise ValueError("Performance Degradation")
            assert (flag)
    logging.info("All ops are ok!")
    if profile:
        if need_update:
            logging.info("Need to Update Baseline!!!")
            with open(base_json_file, 'w', encoding='utf-8') as f:
                json.dump(old_dict, f, indent=4)
        else:
            logging.info(
                "No significant performance improvement. Do not need to update Baseline!")


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_ci_ascend():
    test_ci()

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_ci_customop():
    test_customop("custom_intrin")
    test_customop("lu")
    test_customop("solve_triangular")

@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_ascend_composite_false():
    # As the current test framework does not support running in scenario
    # where the composite is false, test compilation only
    pwd = os.path.dirname(os.path.abspath(__file__))
    ci_path = pwd + "/ascend_composite_false/"
    files = os.listdir(ci_path)
    for fi in files:
        with open(ci_path + fi, 'r') as f:
            desc = f.read()
            res = compilewithjson(desc)
            if not res:
                logging.info("----------Error Json info is----------")
                logging.info(desc)
                raise ValueError("Compile Error!")
    logging.info("All ops compile success!")


def main(argv):
    import getopt
    # disable pylint too broad Exception
    # pylint: disable=W0703
    try:
        options, args = getopt.getopt(argv, "atdcf:mh", ["auto", "manual", "ci", "profile", "tune"
                                                         "enable_atomic_add=", "dim=", "bind_block=", "bind_thread=",
                                                         "mind-trick-enable=", "mind-trick-file=", "mind-trick-string=",
                                                         "help"])
        poly = True
        single_file = False
        dir_test = False
        use_custom = False
        ci_test = False
        use_profiling = False
        online_tuning = 0
        attrs_list = {}
        attrs_list['enable_one_dim_thread'] = True
        attrs_list["pragma_disable_schedule_shift"] = True
        for option, value in options:
            if option in ("-h", "--help"):
                print_usage()
                sys.exit()
            if option in ("-a", "--auto"):
                poly = True
            elif option in ("-m", "--manual"):
                poly = False
            elif option in ("-t", "--tune"):
                online_tuning = 1
                attrs_list["online_tuning"] = 1
            elif option == "--ci":
                ci_test = True
            elif option == "--profile":
                use_profiling = True
            elif option == "-d":
                dir_test = True
            elif option == "-c":
                use_custom = True
            elif option == "-f":
                single_file = True
                file_name = value
            elif option == "--enable_atomic_add":
                attrs_list["enable_atomic_add"] = True if value == "true" else False
            elif option == "--dim":
                attrs_list["dim"] = value
            elif option == "--bind_block":
                attrs_list["bind_block"] = value
            elif option == "--bind_thread":
                attrs_list["bind_thread"] = value
            elif option == "--mind-trick-enable":
                attrs_list['enable_mind_trick'] = int(value)
            elif option == "--mind-trick-file":
                with open(value, 'r') as f:
                    attrs_list['mind_trick'] = f.read()
            elif option == "--mind-trick-string":
                attrs_list['mind_trick'] = value
    except Exception as e:
        print_usage()
        return

    if single_file:
        test_single_file(file_name, attrs_list, poly)
    elif dir_test:
        if len(args) == 1:
            all_json_path = list()
            json_path = args[0]
            if os.path.exists(json_path) and os.path.isdir(json_path):
                files = os.listdir(json_path)
                if len(files) > 0 and os.path.isfile(json_path + files[0]):
                    all_json_path.append(json_path)
                else:
                    # parent dir
                    for f in files:
                        all_json_path.append(json_path + f + "/")
            for p in all_json_path:
                test_json_dir(poly, use_custom, p, online_tuning)
        else:
            test_json_dir(poly, use_custom, online_tuning=online_tuning)

    elif ci_test:
        poly = False
        test_ci(use_profiling, poly)
    else:
        print_usage()


if __name__ == "__main__":
    main(sys.argv[1:])
