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
from ai_kernel_generator.core.agent.coder import Coder, get_inspirations
from ai_kernel_generator.core.agent.agent_base import AgentBase


class TestCoderUtils:
    """测试Coder工具函数"""

    def test_get_inspirations_empty_list(self):
        """测试获取空灵感列表"""
        result = get_inspirations([])
        assert result == ""

    def test_get_inspirations_valid_list(self):
        """测试获取有效灵感列表"""
        inspirations = [
            {
                "strategy_mode": "evolution",
                "impl_code": "test code 1",
                "profile": (1.0, 2.0, 2.0)
            },
            {
                "strategy_mode": "evolution",
                "impl_code": "test code 2",
                "profile": 3.0
            }
        ]
        
        result = get_inspirations(inspirations)
        assert "test code 1" in result
        assert "test code 2" in result
        assert "加速比: 2.00x" in result
        assert "代码执行耗时: 3.0000s" in result

    def test_get_inspirations_invalid_type(self):
        """测试获取包含无效类型的灵感列表"""
        inspirations = [
            "invalid_type",  # 非字典类型
            {
                "strategy_mode": "evolution",
                "impl_code": "test code",
                "profile": 1.0
            }
        ]
        
        result = get_inspirations(inspirations)
        assert "test code" in result

    def test_get_inspirations_empty_code(self):
        """测试获取包含空代码的灵感列表"""
        inspirations = [
            {
                "strategy_mode": "evolution",
                "impl_code": "",  # 空代码
                "profile": 1.0
            },
            {
                "strategy_mode": "evolution",
                "impl_code": "test code",
                "profile": 1.0
            }
        ]
        
        result = get_inspirations(inspirations)
        assert "test code" in result
        assert "Inspiration 1" not in result  # 空代码不应该被包含


class TestCoder:
    """测试Coder类"""

    def test_coder_init_success(self):
        """测试Coder成功初始化"""
        config = {
            "agent_model_config": {
                "coder": "deepseek_r1_default",
                "api_generator": "deepseek_r1_default"
            },
            "docs_dir": {
                "coder": "resources/docs/triton_docs"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.coder.create_step_parser') as mock_parser:
            mock_parser.return_value = Mock()
            mock_parser.return_value.get_format_instructions.return_value = "test format instructions"
            
            coder = Coder(
                op_name="test_op",
                task_desc="test task description",
                dsl="triton",
                framework="torch",
                backend="cuda",
                arch="a100",
                config=config
            )
            
            assert coder.op_name == "test_op"
            assert coder.task_desc == "test task description"
            assert coder.dsl == "triton"
            assert coder.framework == "torch"
            assert coder.backend == "cuda"
            assert coder.arch == "a100"
            assert coder.func_name == "test_op_triton_torch"

    def test_coder_init_missing_config(self):
        """测试Coder初始化时缺少配置"""
        with pytest.raises(ValueError, match="config is required for Coder"):
            Coder(
                op_name="test_op",
                task_desc="test task description",
                dsl="triton",
                framework="torch",
                backend="cuda",
                arch="a100"
                # 缺少config参数
            )

    def test_coder_init_missing_parser(self):
        """测试Coder初始化时缺少解析器"""
        config = {
            "agent_model_config": {
                "coder": "deepseek_r1_default"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.coder.create_step_parser') as mock_parser:
            mock_parser.return_value = None
            
            with pytest.raises(ValueError, match="Failed to create coder parser"):
                Coder(
                    op_name="test_op",
                    task_desc="test task description",
                    dsl="triton",
                    framework="torch",
                    backend="cuda",
                    arch="a100",
                    config=config
                )

    def test_load_doc_swft_backend(self):
        """测试加载SWFT后端文档"""
        config = {
            "agent_model_config": {
                "coder": "deepseek_r1_default"
            },
            "docs_dir": {
                "coder": "resources/docs/swft_docs"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.coder.create_step_parser') as mock_parser:
            mock_parser.return_value = Mock()
            mock_parser.return_value.get_format_instructions.return_value = "test format instructions"
            
            coder = Coder(
                op_name="test_op",
                task_desc="test task description",
                dsl="swft",
                framework="numpy",
                backend="ascend",
                arch="ascend310p3",
                config=config
            )
            
            # 测试加载文档 - 模拟文件存在且有内容的情况
            with patch('os.path.exists', return_value=True):
                with patch('builtins.open', mock_open(read_data="test doc content")):
                    with patch('ai_kernel_generator.core.agent.coder.get_swft_docs_content', return_value="swft docs content"):
                        content = coder.load_doc("test_doc.md")
                        # 当文件存在且有内容时，应该返回该内容
                        assert content == "test doc content"

    def test_load_doc_swft_backend_fallback(self):
        """测试SWFT后端文档加载失败时的降级处理"""
        config = {
            "agent_model_config": {
                "coder": "deepseek_r1_default"
            },
            "docs_dir": {
                "coder": "resources/docs/swft_docs"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.coder.create_step_parser') as mock_parser:
            mock_parser.return_value = Mock()
            mock_parser.return_value.get_format_instructions.return_value = "test format instructions"
            
            coder = Coder(
                op_name="test_op",
                task_desc="test task description",
                dsl="swft",
                framework="numpy",
                backend="ascend",
                arch="ascend310p3",
                config=config
            )
            
            # 测试加载文档失败时的降级处理
            with patch.object(coder, 'read_file', side_effect=Exception("test error")):
                with patch('ai_kernel_generator.core.agent.coder.get_swft_docs_content', return_value="swft docs content"):
                    content = coder.load_doc("test_doc.md")
                    assert content == "swft docs content"

    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.glob')
    def test_load_dsl_examples_success(self, mock_glob, mock_exists):
        """测试成功加载DSL示例"""
        mock_exists.return_value = True
        
        # 模拟glob返回文件路径
        mock_py_file = Mock()
        mock_py_file.suffix = '.py'
        mock_py_file.name = 'torch_example.py'
        mock_glob.return_value = [mock_py_file]
        
        config = {
            "agent_model_config": {
                "coder": "deepseek_r1_default"
            },
            "docs_dir": {
                "coder": "resources/docs/triton_docs"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.coder.create_step_parser') as mock_parser:
            mock_parser.return_value = Mock()
            mock_parser.return_value.get_format_instructions.return_value = "test format instructions"
            
            with patch('builtins.open', mock_open(read_data="test example code")):
                coder = Coder(
                    op_name="test_op",
                    task_desc="test task description",
                    dsl="triton",
                    framework="torch",
                    backend="cuda",
                    arch="a100",
                    config=config
                )
                
                examples = coder._load_dsl_examples()
                assert "test example code" in examples

    @patch('pathlib.Path.exists')
    def test_load_dsl_examples_no_directory(self, mock_exists):
        """测试DSL示例目录不存在"""
        mock_exists.return_value = False
        
        config = {
            "agent_model_config": {
                "coder": "deepseek_r1_default"
            },
            "docs_dir": {
                "coder": "resources/docs/triton_docs"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.coder.create_step_parser') as mock_parser:
            mock_parser.return_value = Mock()
            mock_parser.return_value.get_format_instructions.return_value = "test format instructions"
            
            coder = Coder(
                op_name="test_op",
                task_desc="test task description",
                dsl="triton",
                framework="torch",
                backend="cuda",
                arch="a100",
                config=config
            )
            
            examples = coder._load_dsl_examples()
            assert examples == ""

    @patch('pathlib.Path.exists')
    def test_load_dsl_examples_empty_framework(self, mock_exists):
        """测试框架为空时加载DSL示例"""
        config = {
            "agent_model_config": {
                "coder": "deepseek_r1_default"
            },
            "docs_dir": {
                "coder": "resources/docs/triton_docs"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.coder.create_step_parser') as mock_parser:
            mock_parser.return_value = Mock()
            mock_parser.return_value.get_format_instructions.return_value = "test format instructions"
            
            coder = Coder(
                op_name="test_op",
                task_desc="test task description",
                dsl="triton",
                framework="",  # 空框架
                backend="cuda",
                arch="a100",
                config=config
            )
            
            examples = coder._load_dsl_examples()
            assert examples == ""