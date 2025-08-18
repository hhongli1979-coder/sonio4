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
from ai_kernel_generator.core.trace import Trace, AgentRecord


class TestTrace:
    """测试Trace类"""

    def test_trace_init(self):
        """测试Trace初始化"""
        trace = Trace("test_op", "test_task", "/test/log/dir")
        
        assert trace.op_name == "test_op"
        assert trace.task_id == "test_task"
        assert trace.log_dir == "/test/log/dir"
        assert trace.trace_list == []

    def test_agent_record_init(self):
        """测试AgentRecord初始化"""
        record = AgentRecord(
            agent_name="test_agent",
            result="test_result",
            prompt="test_prompt",
            reasoning="test_reasoning",
            error_log="test_error",
            profile_res=(1.0, 2.0, 3.0)
        )
        
        assert record.agent_name == "test_agent"
        assert record.result == "test_result"
        assert record.prompt == "test_prompt"
        assert record.reasoning == "test_reasoning"
        assert record.error_log == "test_error"
        assert record.profile_res == (1.0, 2.0, 3.0)

    def test_agent_record_init_defaults(self):
        """测试AgentRecord默认值初始化"""
        record = AgentRecord(agent_name="test_agent")
        
        assert record.agent_name == "test_agent"
        assert record.result == ""
        assert record.prompt == ""
        assert record.reasoning == ""
        assert record.error_log == ""
        assert record.profile_res == ()

    def test_insert_agent_record(self):
        """测试插入agent记录"""
        trace = Trace("test_op", "test_task", "/test/log/dir")
        
        trace.insert_agent_record(
            agent_name="test_agent",
            result="test_result",
            prompt="test_prompt",
            reasoning="test_reasoning",
            error_log="test_error",
            profile_res=(1.0, 2.0, 3.0)
        )
        
        assert len(trace.trace_list) == 1
        record = trace.trace_list[0]
        assert record.agent_name == "test_agent"
        assert record.result == "test_result"
        assert record.prompt == "test_prompt"
        assert record.reasoning == "test_reasoning"
        assert record.error_log == "test_error"
        assert record.profile_res == (1.0, 2.0, 3.0)

    @patch('os.makedirs')
    @patch('builtins.open', new_callable=mock_open)
    def test_save_parameters_to_files(self, mock_file, mock_makedirs):
        """测试保存参数到文件"""
        trace = Trace("test_op", "test_task", "/test/log/dir")
        
        params = [
            ("param1", "content1"),
            ("param2", "content2")
        ]
        
        with patch('os.path.expanduser', return_value="/expanded/test/log/dir"):
            trace.save_parameters_to_files("test_agent", params)
            
            # 验证目录创建
            mock_makedirs.assert_called_once()
            
            # 验证文件写入
            assert mock_file.call_count == 2

    @patch('os.makedirs')
    @patch('builtins.open', new_callable=mock_open)
    def test_insert_agent_record_with_file_save(self, mock_file, mock_makedirs):
        """测试插入agent记录时保存文件"""
        trace = Trace("test_op", "test_task", "/test/log/dir")
        
        with patch('os.path.expanduser', return_value="/expanded/test/log/dir"):
            trace.insert_agent_record(
                agent_name="designer",
                result='{"code": "test code"}',
                prompt="test prompt",
                reasoning="test reasoning"
            )
            
            # 验证文件被写入
            assert mock_file.called

    @patch('os.makedirs')
    @patch('builtins.open', new_callable=mock_open)
    def test_insert_agent_record_verifier_with_error(self, mock_file, mock_makedirs):
        """测试插入verifier记录时保存错误日志文件"""
        trace = Trace("test_op", "test_task", "/test/log/dir")
        
        with patch('os.path.expanduser', return_value="/expanded/test/log/dir"):
            trace.insert_agent_record(
                agent_name="verifier",
                error_log="test error log"
            )
            
            # 验证错误日志文件被写入
            assert mock_file.called

    @patch('os.makedirs')
    @patch('builtins.open', new_callable=mock_open)
    def test_save_parsed_code(self, mock_file, mock_makedirs):
        """测试保存解析后的代码"""
        trace = Trace("test_op", "test_task", "/test/log/dir")
        
        params = [
            ("code", "test code"),
            ("explanation", "test explanation")
        ]
        
        with patch('os.path.expanduser', return_value="/expanded/test/log/dir"):
            trace.save_parsed_code("test_agent", params)
            
            # 验证目录创建
            mock_makedirs.assert_called_once()
            
            # 验证文件写入
            mock_file.assert_called_once()

    @patch('os.makedirs')
    @patch('builtins.open', new_callable=mock_open)
    def test_insert_conductor_agent_record(self, mock_file, mock_makedirs):
        """测试插入conductor记录"""
        trace = Trace("test_op", "test_task", "/test/log/dir")
        
        with patch('os.path.expanduser', return_value="/expanded/test/log/dir"):
            trace.insert_conductor_agent_record(
                res="test result",
                prompt="test prompt",
                reasoning="test reasoning",
                agent_name="decision"
            )
            
            # 验证目录创建
            mock_makedirs.assert_called_once()
            
            # 验证文件写入 - 应该调用3次open（result, prompt, reasoning）
            assert mock_file.call_count == 3