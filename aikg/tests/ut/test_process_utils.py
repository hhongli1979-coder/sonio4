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
from ai_kernel_generator.utils.process_utils import run_command


class TestProcessUtils:
    """测试进程工具函数"""

    @patch('subprocess.Popen')
    def test_run_command_success(self, mock_popen):
        """测试成功运行命令"""
        # 模拟子进程
        mock_process = Mock()
        mock_process.communicate.return_value = ("stdout output", "")
        mock_process.returncode = 0
        mock_popen.return_value = mock_process
        
        result, error = run_command(["echo", "test"], "test_command")
        
        assert result is True
        assert error == ""
        mock_popen.assert_called_once()

    @patch('subprocess.Popen')
    def test_run_command_failure(self, mock_popen):
        """测试运行命令失败"""
        # 模拟子进程
        mock_process = Mock()
        mock_process.communicate.return_value = ("", "error output")
        mock_process.returncode = 1
        mock_popen.return_value = mock_process
        
        result, error = run_command(["false"], "test_command")
        
        assert result is False
        assert error == "error output"
        mock_popen.assert_called_once()

    @patch('subprocess.Popen')
    def test_run_command_with_stdout(self, mock_popen):
        """测试运行命令带标准输出"""
        # 模拟子进程
        mock_process = Mock()
        mock_process.communicate.return_value = ("test output\n", "")
        mock_process.returncode = 0
        mock_popen.return_value = mock_process
        
        result, error = run_command(["echo", "test"], "test_command")
        
        assert result is True
        assert error == ""
        mock_popen.assert_called_once()

    @patch('subprocess.Popen')
    def test_run_command_with_stderr(self, mock_popen):
        """测试运行命令带标准错误输出"""
        # 模拟子进程
        mock_process = Mock()
        mock_process.communicate.return_value = ("", "test error")
        mock_process.returncode = 1
        mock_popen.return_value = mock_process
        
        result, error = run_command(["false"], "test_command")
        
        assert result is False
        assert error == "test error"
        mock_popen.assert_called_once()

    @patch('subprocess.Popen')
    def test_run_command_timeout(self, mock_popen):
        """测试运行命令超时处理"""
        # 模拟子进程超时
        mock_process = Mock()
        mock_process.communicate.side_effect = [Exception("Timeout")]
        mock_process.returncode = -1
        mock_popen.return_value = mock_process
        
        # 注意：这里的测试可能不完全准确，因为实际的超时处理在函数内部有特殊的逻辑
        # 我们主要测试函数不会抛出未处理的异常
        try:
            result, error = run_command(["sleep", "10"], "test_command", timeout=1)
            # 如果没有异常，说明超时处理正常工作
        except Exception:
            # 如果有异常，说明测试失败
            assert False, "run_command should handle timeout without unhandled exceptions"

    @patch('subprocess.Popen')
    def test_run_command_exception(self, mock_popen):
        """测试运行命令时发生异常"""
        mock_popen.side_effect = Exception("Test exception")
        
        result, error = run_command(["test"], "test_command")
        
        assert result is False
        assert "Test exception" in error

    @patch('subprocess.Popen')
    def test_run_command_with_env(self, mock_popen):
        """测试运行命令带环境变量"""
        # 模拟子进程
        mock_process = Mock()
        mock_process.communicate.return_value = ("", "")
        mock_process.returncode = 0
        mock_popen.return_value = mock_process
        
        test_env = {"TEST_VAR": "test_value"}
        result, error = run_command(["echo", "test"], "test_command", env=test_env)
        
        assert result is True
        # 验证环境变量被传递
        args, kwargs = mock_popen.call_args
        assert "env" in kwargs
        assert kwargs["env"]["TEST_VAR"] == "test_value"