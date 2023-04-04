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
import shutil

SUPPORTED_INPUT_NUM = [1, 2, 3, 4, 5, 6, 7]
SUPPORTED_OUTPUT_NUM = [1, 2, 3, 4, 5]


def gen_custom_op_files(arch, save_path):
    cur_path = os.path.split(os.path.realpath(__file__))[0]
    if not os.path.isdir(save_path):
        os.makedirs(save_path)
    saved_path = os.path.realpath(save_path)
    if save_path == cur_path:
        raise RuntimeError("Save path can not be same with current python script file path: {}".format(cur_path))

    # generate custom ops registration information file
    device_arch = arch.lower()
    ops_info_save_path = os.path.join(saved_path, "aic-{}-ops-info.json".format(device_arch))
    op_type_list = []
    ops_info = {}
    for input_num in SUPPORTED_INPUT_NUM:
        for output_num in SUPPORTED_OUTPUT_NUM:
            op_type = "Fused_x{}_y{}".format(input_num, output_num)
            op_type_list.append(op_type)
            ops_info[op_type] = {"attr": {"list": "info_path"},
                                 "attr_info_path": {"paramType": "required", "type": "str", "value": "all"},
                                 "opFile": {"value": "custom"},
                                 "opInterface": {"value": "custom"},
                                 "dynamicFormat": {"flag": "true"}}
            for i in range(input_num):
                ops_info[op_type]["input" + str(i)] = {"name": "x" + str(i),
                                                       "paramType": "required",
                                                       "shape": "all"}
            for i in range(output_num):
                ops_info[op_type]["output" + str(i)] = {"name": "y" + str(i),
                                                        "paramType": "required",
                                                        "shape": "all"}
    with open(ops_info_save_path, 'w') as f:
        f.write(json.dumps(ops_info, indent=4))

    # custom op dsl file
    with open(os.path.join(saved_path, "__init__.py"), 'w') as _:
        pass
    custom_dsl = os.path.join(cur_path, "custom.py")
    compiler = os.path.join(cur_path, "compiler.py")
    shutil.copy(custom_dsl, saved_path)
    shutil.copy(compiler, saved_path)
