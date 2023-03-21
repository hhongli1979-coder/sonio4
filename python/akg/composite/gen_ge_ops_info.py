#!/usr/bin/env python3
# coding: utf-8
# Copyright 2023 Huawei Technologies Co., Ltd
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
import json

FILE_HEAD = """#include "graph/operator_reg.h"
#include <string>
#include <vector>
#include <iostream>

namespace ge {
static graphStatus CustomInferFunc(Operator &cus_op) {
  // output_names
  std::vector<std::string> output_names;
  auto status = cus_op.GetAttr("output_names", output_names);
  if (status != 0) {
    return -1;
  }
  if (output_names.empty()) {
    return -1;
  }

  // output_shapes
  std::vector<std::vector<int64_t>> output_shapes;
  status = cus_op.GetAttr("output_shapes", output_shapes);
  if (status != 0) {
    return -1;
  }
  if (output_shapes.size() != output_names.size()) {
    return -1;
  }

  // output_formats
  std::vector<int32_t> output_formats;
  status = cus_op.GetAttr("output_formats", output_formats);
  if (status != 0) {
    return -1;
  }
  if (output_formats.size() != output_names.size()) {
    return -1;
  }

  // output_types
  std::vector<int32_t> output_types;
  status = cus_op.GetAttr("output_types", output_types);
  if (status != 0) {
    return -1;
  }
  if (output_types.size() != output_names.size()) {
    return -1;
  }

  // Update output tensor desc
  for (size_t i = 0; i < output_names.size(); ++i) {
    TensorDesc output_desc(ge::Shape(output_shapes[i]), static_cast<Format>(output_formats[i]),
                           static_cast<DataType>(output_types[i]));
    cus_op.UpdateOutputDesc(output_names[i], output_desc);
  }

  return 0;
}
}  // namespace ge

"""

CMAKE_CONTENT = """cmake_minimum_required(VERSION 3.14)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)
project(cust_op_proto)

set(OP_PROTO_TARGET cust_op_proto)
set(ASCEND_PATH $ENV{ASCEND_HOME})
set(ASCEND_INC "${ASCEND_PATH}/latest/include")
message("ASCEND_INC" ${ASCEND_INC})
include_directories(${ASCEND_INC})
add_library(${OP_PROTO_TARGET} SHARED custom_op_reg.cc)
"""


def get_all_file_path(search_path, all_file_path):
    if os.path.isfile(search_path):
        all_file_path.append(search_path)
    elif os.path.isdir(search_path):
        for root, _, files in os.walk(search_path):
            for f in files:
                all_file_path.append(os.path.join(root, f))
    else:
        raise RuntimeError("Not a directory or a file: {}".format(search_path))
    

def gen_ge_ops_info(akg_info_path, save_path):
    all_file_path = []
    get_all_file_path(akg_info_path, all_file_path)

    # generate custom ops registration information library
    ops_info = {}
    op_type_list = []
    ops_info_save_path = ""
    for file_path in all_file_path:
        if file_path.endswith(".info"):
            with open(file_path, 'r') as f:
                info_str = f.read()
                desc = json.loads(info_str)
                # set ops_info_save_path and infer_macro_save_path
                if not ops_info_save_path:
                    info_file_name = "aic-" + desc["target_info"]["arch"].lower() + "-ops-info.json"
                    ops_info_save_path = os.path.join(save_path, info_file_name)
                    # infer_macro_save_path = os.path.join(save_path, macro_file_name)
                op_type = desc["op"]
                if op_type in ops_info:
                    continue
                op_type_list.append(op_type)
                ops_info[op_type] = {"attr": {"list": "info_path"},
                                     "attr_info_path": {"paramType": "required", "type": "str", "value": "all"},
                                     "opFile": {"value": "custom"},
                                     "opInterface": {"value": "custom"},
                                     "dynamicFormat": {"flag": "true"}}
                for i, _ in enumerate(desc["input_desc"]):
                    ops_info[op_type]["input" + str(i)] = {"name": "x" + str(i),
                                                           "paramType": "required",
                                                           "shape": "all"}
                for i, _ in enumerate(desc["output_desc"]):
                    ops_info[op_type]["output" + str(i)] = {"name": "y" + str(i),
                                                            "paramType": "required",
                                                            "shape": "all"}
    with open(ops_info_save_path, 'w') as f:
        f.write(json.dumps(ops_info, indent=4))

    # generate a cc file which can be compiled to custom ops prototype library
    cc_file = os.path.join(save_path, "custom_op_reg.cc")
    with open(cc_file, 'w') as f:
        f.write(FILE_HEAD)
        f.write("namespace ge{ \n")
        for _, op_type in enumerate(op_type_list):
            f.write("  COMMON_INFER_FUNC_REG({}, CustomInferFunc);\n".format(op_type))
        f.write("}  // namespace ge \n")
    
    # generate CMakeLists.txt
    cmake_file = os.path.join(save_path, "CMakeLists.txt")
    with open(cmake_file, 'w') as f:
        f.write(CMAKE_CONTENT)
