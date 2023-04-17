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
import pytest
import akg.utils as utils
from tests.common.base import TestBase
from tests.common.test_run import conv_run

############################################################
# TestCase= class: put to tests/*/
############################################################
class TestCase(TestBase):
    def setup(self):
        case_name = "conv"
        case_path = os.getcwd()

        self.params_init(case_name, case_path)

        self.args_default = [
            # ("000_case", conv_run, ((32, 64, 56, 56), (64, 64, 3, 3), (1, 1), (1, 1, 1, 1), (1,1), "float32", "float32", "NCHW"), ["level0"]),
            ("001_case", conv_run, ((16, 4, 4, 16), (16, 3, 3, 16), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("002_case", conv_run, ((64, 6, 6, 64), (64, 3, 3, 64), (1, 1), (0, 0, 0, 0), (1, 1), "float16", "float32"), ["level0"]),
            ("003_case", conv_run, ((64, 6, 6, 64), (64, 3, 3, 64), (1, 1), (0, 0, 0, 0), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 4, 4, 16), (16, 3, 3, 16), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 9, 9, 128), (32, 3, 3, 128), (1, 1), (0, 0, 0, 0), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 7, 7, 128), (32, 3, 3, 128), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 7, 7, 160), (320, 3, 3, 160), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 7, 7, 32), (128, 3, 3, 32), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 7, 7, 48), (128, 3, 3, 48), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 27, 27, 64), (192, 5, 5, 64), (1, 1), (2, 2, 2, 2), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 5, 5, 16), (16, 3, 3, 16), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 6, 6, 16), (16, 3, 3, 16), (1, 1), (0, 0, 0, 0), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 6, 6, 16), (16, 3, 3, 16), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 7, 7, 16), (16, 3, 3, 16), (1, 1), (0, 0, 0, 0), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 11, 11, 16), (16, 3, 3, 16), (1, 1), (0, 0, 0, 0), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((32, 7, 7, 32), (192, 3, 3, 32), (2, 2), (0, 0, 0, 0), (1, 1), "float16", "float16"), ["level0"]),
            ("002_case", conv_run, ((64, 6, 6, 64), (64, 3, 3, 64), (1, 1), (0, 0, 0, 0), (1, 1), "float16", "float32"), ["level0"]),
            ("001_case", conv_run, ((16, 13, 13, 192), (384, 3, 3, 192), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 14, 14, 32), (128, 3, 3, 32), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 14, 14, 112), (224, 3, 3, 112), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 14, 14, 512), (1024, 3, 3, 512), (2, 2), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 28, 28, 32), (96, 3, 3, 32), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 28, 28, 256), (256, 3, 3, 256), (1, 1), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
            ("001_case", conv_run, ((16, 28, 28, 256), (512, 3, 3, 256), (2, 2), (1, 1, 1, 1), (1, 1), "float16", "float16"), ["level0"]),
        ]
        return True

    @pytest.mark.level0
    @pytest.mark.platform_x86_gpu_training
    @pytest.mark.env_onecard
    def test_gpu_level0(self):
        return self.run_cases(self.args_default, utils.CUDA, "level0")
    
    # @pytest.mark.level0
    # @pytest.mark.platform_x86_cpu
    # @pytest.mark.env_onecard
    # def test_cpu_level0(self):
    #     return self.run_cases(self.args_default, utils.LLVM, "level0")

    def teardown(self):
        self._log.info("{0} Teardown".format(self.casename))
        super(TestCase, self).teardown()
        return