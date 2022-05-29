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
import os
import pytest
import akg.utils as utils
from tests.common.base import TestBase
from tests.common.test_run.cpu import layout_transform_run

############################################################
# TestCase= class: put to tests/*/
############################################################


class TestCase(TestBase):
    def setup(self):
        case_name = "layout_transform"
        case_path = os.getcwd()

        self.params_init(case_name, case_path)

        self.args_default = [
            # ("000_case", conv2d_run, ((1, 4, 28, 28, 8), (8, 4, 3, 3, 8, 8), (1, 1),
            #  (0, 0, 0, 0), (1, 1), "float32", "NCHWc", "NCHWc", False), ["level0"]),
        ]

        return True

    @pytest.mark.level0
    @pytest.mark.platform_x86_cpu
    @pytest.mark.env_onecard
    def test_cpu_level0(self):
        return self.run_cases(self.args_default, utils.LLVM, "level0")

    def teardown(self):
        self._log.info("{0} Teardown".format(self.casename))
        super(TestCase, self).teardown()
        return


if __name__ == "__main__":
    os.environ["AKG_NUM_THREADS"] = "32"
    default_attrs = {
        "target": "llvm -mcpu=core-avx2",
        "profiling": True
    }

    # tests of performance
    layout_transform_run((1, 32, 56, 56, 8), "float32", "NCHW8c", "NCHW", True, default_attrs)
    layout_transform_run((1, 32, 56, 56, 8), "float32", "NCHW8c", "NCHW4c", True, default_attrs)
    layout_transform_run((1, 32, 56, 56, 8), "float32", "NCHW8c", "NHWC", True, default_attrs)
    layout_transform_run((12, 32, 56, 56), "float32", "NCHW", "NHWC", True, default_attrs)


# layout_transform dsl example:
#
# import akg
# import tvm

# x = akg.tvm.placeholder((1, 64, 56, 56), name = "x")
# weight = akg.tvm.placeholder((64, 64, 3, 3), name = "weight")

# x_pack = akg.topi.layout_transform(x, "NCHW", "NCHW8c")
# weight_pack = akg.topi.layout_transform(weight, "OIHW", "OIHW8i8o")