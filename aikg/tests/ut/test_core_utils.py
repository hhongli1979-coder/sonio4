# Copyright 2025 Huawei Technologies Co., Ltd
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

import pytest
from ai_kernel_generator.core.utils import check_backend_arch, check_dsl, check_task_type, check_task_config


class TestCoreUtils:
    """测试核心工具函数"""

    # 测试 check_backend_arch
    def test_check_backend_arch_valid_ascend(self):
        """测试有效的Ascend后端配置"""
        # 应该不抛出异常
        check_backend_arch("ascend", "ascend910b4")
        check_backend_arch("ascend", "ascend310p3")

    def test_check_backend_arch_valid_cuda(self):
        """测试有效的CUDA后端配置"""
        # 应该不抛出异常
        check_backend_arch("cuda", "a100")
        check_backend_arch("cuda", "v100")

    def test_check_backend_arch_valid_cpu(self):
        """测试有效的CPU后端配置"""
        # 应该不抛出异常
        check_backend_arch("cpu", "x86_64")
        check_backend_arch("cpu", "aarch64")

    def test_check_backend_arch_invalid_backend(self):
        """测试无效的后端"""
        with pytest.raises(ValueError, match="backend must be ascend, cuda or cpu"):
            check_backend_arch("invalid_backend", "ascend910b4")

    def test_check_backend_arch_invalid_ascend_arch(self):
        """测试无效的Ascend架构"""
        with pytest.raises(ValueError, match="ascend backend only support"):
            check_backend_arch("ascend", "invalid_arch")

    def test_check_backend_arch_invalid_cuda_arch(self):
        """测试无效的CUDA架构"""
        with pytest.raises(ValueError, match="cuda backend only support"):
            check_backend_arch("cuda", "invalid_arch")

    def test_check_backend_arch_invalid_cpu_arch(self):
        """测试无效的CPU架构"""
        with pytest.raises(ValueError, match="cpu backend only support"):
            check_backend_arch("cpu", "invalid_arch")

    # 测试 check_dsl
    def test_check_dsl_valid(self):
        """测试有效的DSL类型"""
        # 应该不抛出异常
        check_dsl("triton")
        check_dsl("triton-russia")
        check_dsl("swft")

    def test_check_dsl_invalid(self):
        """测试无效的DSL类型"""
        with pytest.raises(ValueError, match="dsl must be triton or swft"):
            check_dsl("invalid_dsl")

    # 测试 check_task_type
    def test_check_task_type_valid(self):
        """测试有效的任务类型"""
        # 应该不抛出异常
        check_task_type("precision_only")
        check_task_type("profile")

    def test_check_task_type_invalid(self):
        """测试无效的任务类型"""
        with pytest.raises(ValueError, match="task_type must be precision_only or profile"):
            check_task_type("invalid_task_type")

    # 测试 check_task_config
    def test_check_task_config_valid_combinations(self):
        """测试有效的配置组合"""
        valid_combinations = [
            ("mindspore", "ascend", "ascend910b4", "triton"),
            ("mindspore", "ascend", "ascend310p3", "swft"),
            ("torch", "ascend", "ascend910b4", "triton"),
            ("torch", "ascend", "ascend310p3", "swft"),
            ("torch", "cuda", "a100", "triton"),
            ("numpy", "ascend", "ascend310p3", "swft"),
        ]
        
        for framework, backend, arch, dsl in valid_combinations:
            # 应该不抛出异常
            check_task_config(framework, backend, arch, dsl)

    def test_check_task_config_invalid_framework(self):
        """测试无效的框架"""
        with pytest.raises(ValueError, match="Unsupported framework"):
            check_task_config("invalid_framework", "ascend", "ascend910b4", "triton")

    def test_check_task_config_invalid_backend(self):
        """测试无效的后端"""
        with pytest.raises(ValueError, match="does not support backend"):
            check_task_config("mindspore", "invalid_backend", "ascend910b4", "triton")

    def test_check_task_config_invalid_arch(self):
        """测试无效的架构"""
        with pytest.raises(ValueError, match="does not support arch"):
            check_task_config("mindspore", "ascend", "invalid_arch", "triton")

    def test_check_task_config_invalid_dsl(self):
        """测试无效的DSL"""
        with pytest.raises(ValueError, match="does not support dsl"):
            check_task_config("mindspore", "ascend", "ascend910b4", "invalid_dsl")

    def test_check_task_config_mismatched_combination(self):
        """测试不匹配的组合"""
        # ascend910b4只支持triton，但使用了swft
        with pytest.raises(ValueError, match="does not support dsl"):
            check_task_config("mindspore", "ascend", "ascend910b4", "swft")
            
        # cuda只支持triton，但使用了swft
        with pytest.raises(ValueError, match="does not support dsl"):
            check_task_config("torch", "cuda", "a100", "swft")
            
        # numpy只支持swft，但使用了triton
        with pytest.raises(ValueError, match="does not support dsl"):
            check_task_config("numpy", "ascend", "ascend310p3", "triton")