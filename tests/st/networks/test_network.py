# Copyright 2021 Huawei Technologies Co., Ltd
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
import subprocess
import pytest
from tests.common.base import get_splitted_cases
from tests.st.composite.test_composite_json import test_single_file
from tests.st.networks.comm_functions import compare_base_line

@pytest.mark.skip
def test_network(backend, network, level, split_nums=1, split_idx=0, check_performance=False):
    pwd = os.path.dirname(os.path.abspath(__file__))
    script_file = os.path.join(pwd, "test_composite_json.py")
    def prepare_script(pwd, script_file):
        if os.path.isfile(script_file):
            return
        src = os.path.join(pwd, "../composite/test_composite_json.py")
        subprocess.call("cp %s %s" % (src, script_file), shell=True)
    prepare_script(pwd, script_file)
    output = os.path.join(pwd, "output" + "_" + backend, network, level)
    if not os.path.isdir(output):
        os.makedirs(output)
    files_path = os.path.join(pwd, backend, network, level)
    all_files = os.listdir(files_path)
    files = get_splitted_cases(all_files, split_nums, split_idx)
    for item in files:
        file_path = os.path.join(files_path, item)
        if not check_performance:
            poly = True
            attrs = None
            test_single_file(file_path, attrs, poly, profiling=False)
        else:
            file_name = item.split('.')[0]
            file_result = os.path.join(output, file_name + ".csv")
            if os.path.isfile(file_result):
                os.remove(file_result)
            if subprocess.call("nvprof --csv --log-file %s python3 test_composite_json.py -f %s" %
                (file_result, file_path), shell=True):
                raise ValueError("Test %s failed" % file_path)
            if not compare_base_line(pwd, file_result, network, level, file_name):
                raise ValueError("Performance degradation of %s!" % file_path)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_tensorcore_level0_perf():
    test_network("gpu", "tensorcore", "level0", check_performance=True)    


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.last
def test_fake():
    if True:
        raise ValueError("For test!")