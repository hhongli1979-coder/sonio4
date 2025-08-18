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
from unittest.mock import Mock, patch, mock_open
import json
import os
from pathlib import Path
from ai_kernel_generator.core.verifier.kernel_verifier import KernelVerifier


class TestKernelVerifier:
    """测试Kernel验证器"""

    def test_kernel_verifier_init_success(self):
        """测试Kernel验证器成功初始化"""
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            task_id="test_task",
            framework="torch",
            dsl="triton",
            backend="cuda",
            arch="a100",
            config={"log_dir": "/test/log/dir"}
        )
        
        assert verifier.op_name == "test_op"
        assert verifier.framework_code == "test_framework_code"
        assert verifier.task_id == "test_task"
        assert verifier.framework == "torch"
        assert verifier.dsl == "triton"
        assert verifier.backend == "cuda"
        assert verifier.arch == "a100"
        assert verifier.impl_func_name == "test_op_triton_torch"

    def test_kernel_verifier_init_with_custom_func_name(self):
        """测试Kernel验证器使用自定义函数名初始化"""
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            task_id="test_task",
            framework="torch",
            dsl="triton",
            backend="cuda",
            arch="a100",
            impl_func_name="custom_func_name",
            config={"log_dir": "/test/log/dir"}
        )
        
        assert verifier.impl_func_name == "custom_func_name"

    def test_kernel_verifier_init_invalid_cuda_arch(self):
        """测试Kernel验证器初始化时CUDA后端与无效架构的组合"""
        with pytest.raises(ValueError, match="cuda后端只支持a100和v100架构"):
            KernelVerifier(
                op_name="test_op",
                framework_code="test_framework_code",
                framework="torch",
                dsl="triton",
                backend="cuda",
                arch="invalid_arch",
                config={"log_dir": "/test/log/dir"}
            )

    def test_kernel_verifier_init_invalid_ascend_arch(self):
        """测试Kernel验证器初始化时Ascend后端与无效架构的组合"""
        with pytest.raises(ValueError, match="ascend后端只支持ascend910b4和ascend310p3架构"):
            KernelVerifier(
                op_name="test_op",
                framework_code="test_framework_code",
                framework="torch",
                dsl="triton",
                backend="ascend",
                arch="invalid_arch",
                config={"log_dir": "/test/log/dir"}
            )

    def test_kernel_verifier_init_missing_config(self):
        """测试Kernel验证器初始化时缺少配置"""
        with pytest.raises(ValueError, match="config is required for KernelVerifier"):
            KernelVerifier(
                op_name="test_op",
                framework_code="test_framework_code",
                framework="torch",
                dsl="triton",
                backend="cuda",
                arch="a100"
                # 缺少config参数
            )

    def test_generate_import_statements_triton_torch(self):
        """测试生成Triton+PyTorch的import语句"""
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            framework="torch",
            dsl="triton",
            backend="cuda",
            arch="a100",
            config={"log_dir": "/test/log/dir"}
        )
        
        import_statements = verifier._generate_import_statements()
        assert "import torch" in import_statements
        assert "import triton" in import_statements
        assert "import triton.language as tl" in import_statements

    def test_generate_import_statements_triton_mindspore(self):
        """测试生成Triton+MindSpore的import语句"""
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            framework="mindspore",
            dsl="triton",
            backend="ascend",
            arch="ascend910b4",
            config={"log_dir": "/test/log/dir"}
        )
        
        import_statements = verifier._generate_import_statements()
        assert "import torch" in import_statements
        assert "import triton" in import_statements
        assert "import triton.language as tl" in import_statements
        assert "import mindspore as ms" in import_statements

    def test_generate_import_statements_swft(self):
        """测试生成SWFT的import语句"""
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            framework="numpy",
            dsl="swft",
            backend="ascend",
            arch="ascend310p3",
            config={"log_dir": "/test/log/dir"}
        )
        
        import_statements = verifier._generate_import_statements()
        assert "from swft.core import *" in import_statements
        assert "from swft.api import *" in import_statements
        assert "import numpy as np" in import_statements

    def test_generate_import_statements_numpy(self):
        """测试生成NumPy的import语句"""
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            framework="numpy",
            dsl="custom_dsl",
            backend="cpu",
            arch="x86_64",
            config={"log_dir": "/test/log/dir"}
        )
        
        import_statements = verifier._generate_import_statements()
        assert "import numpy as np" in import_statements

    @patch('os.makedirs')
    @patch('os.path.exists')
    @patch('builtins.open', new_callable=mock_open)
    def test_gen_verify_project(self, mock_file, mock_exists, mock_makedirs):
        """测试生成验证项目"""
        mock_exists.return_value = True
        
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            task_id="test_task",
            framework="torch",
            dsl="triton",
            backend="cuda",
            arch="a100",
            config={"log_dir": "/test/log/dir"}
        )
        
        with patch.object(verifier, '_generate_import_statements', return_value="import torch\n"):
            verifier.gen_verify_project(
                impl_code="test_impl_code",
                verify_dir="/test/verify/dir"
            )
            
            # 验证文件被创建
            assert mock_file.call_count >= 3  # 至少创建3个文件

    @patch('os.path.exists')
    @patch('ai_kernel_generator.core.verifier.kernel_verifier.run_command')
    def test_run_verify_success(self, mock_run_command, mock_exists):
        """测试成功运行验证"""
        mock_exists.return_value = True
        mock_run_command.return_value = (True, "")  # 验证成功
        
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            task_id="test_task",
            framework="torch",
            dsl="triton",
            backend="cuda",
            arch="a100",
            config={"log_dir": "/test/log/dir"}
        )
        
        with patch('os.getcwd', return_value="/original/dir"):
            with patch('os.chdir'):
                result, log = verifier.run_verify("/test/verify/dir")
                
                # 验证命令执行
                mock_run_command.assert_called_once()
                assert result is True

    @patch('os.path.exists')
    @patch('ai_kernel_generator.core.verifier.kernel_verifier.run_command')
    def test_run_verify_failure(self, mock_run_command, mock_exists):
        """测试运行验证失败"""
        mock_exists.return_value = True
        mock_run_command.return_value = (False, "test error")  # 验证失败
        
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            task_id="test_task",
            framework="torch",
            dsl="triton",
            backend="cuda",
            arch="a100",
            config={"log_dir": "/test/log/dir"}
        )
        
        with patch('os.getcwd', return_value="/original/dir"):
            with patch('os.chdir'):
                result, log = verifier.run_verify("/test/verify/dir")
                
                # 验证命令执行
                mock_run_command.assert_called_once()
                assert result is False
                assert log == "test error"

    @patch('os.makedirs')
    @patch('os.path.exists')
    @patch('builtins.open', new_callable=mock_open)
    def test_gen_profile_project(self, mock_file, mock_exists, mock_makedirs):
        """测试生成性能分析项目"""
        mock_exists.return_value = True
        
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            task_id="test_task",
            framework="torch",
            dsl="triton",
            backend="cuda",
            arch="a100",
            config={"log_dir": "/test/log/dir"}
        )
        
        with patch('os.path.expanduser', return_value="/expanded/test/log/dir"):
            verifier.gen_profile_project(
                verify_dir="/test/verify/dir",
                device_id=0,
                warmup_times=5,
                run_times=50
            )
            
            # 验证文件被创建
            assert mock_file.call_count >= 2  # 创建2个性能分析文件

    def test_save_speedup_result(self):
        """测试保存加速比结果"""
        verifier = KernelVerifier(
            op_name="test_op",
            framework_code="test_framework_code",
            task_id="test_task",
            framework="torch",
            dsl="triton",
            backend="cuda",
            arch="a100",
            config={"log_dir": "/test/log/dir"}
        )
        
        with patch('os.makedirs'):
            with patch('builtins.open', mock_open()):
                with patch('os.path.expanduser', return_value="/expanded/test/log/dir"):
                    verifier.save_speedup_result(
                        speedup=2.5,
                        base_time=100.0,
                        gen_time=40.0,
                        unique_dir="test_unique_dir"
                    )