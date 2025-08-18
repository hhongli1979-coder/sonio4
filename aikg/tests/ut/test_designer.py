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
from ai_kernel_generator.core.agent.designer import Designer


class TestDesigner:
    """测试Designer类"""

    def test_designer_init_success(self):
        """测试Designer成功初始化"""
        config = {
            "agent_model_config": {
                "designer": "deepseek_r1_default"
            },
            "docs_dir": {
                "designer": "resources/docs/triton_docs"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.designer.create_step_parser') as mock_parser:
            mock_parser.return_value = Mock()
            mock_parser.return_value.get_format_instructions.return_value = "test format instructions"
            
            designer = Designer(
                op_name="test_op",
                task_desc="test task description",
                dsl="triton",
                backend="cuda",
                arch="a100",
                config=config
            )
            
            assert designer.op_name == "test_op"
            assert designer.task_desc == "test task description"
            assert designer.dsl == "triton"
            assert designer.backend == "cuda"
            assert designer.arch == "a100"

    def test_designer_init_missing_config(self):
        """测试Designer初始化时缺少配置"""
        with pytest.raises(ValueError, match="config is required for Designer"):
            Designer(
                op_name="test_op",
                task_desc="test task description",
                dsl="triton",
                backend="cuda",
                arch="a100"
                # 缺少config参数
            )

    def test_designer_init_missing_parser(self):
        """测试Designer初始化时缺少解析器"""
        config = {
            "agent_model_config": {
                "designer": "deepseek_r1_default"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.designer.create_step_parser') as mock_parser:
            mock_parser.return_value = None
            
            with pytest.raises(ValueError, match="Failed to create designer parser"):
                Designer(
                    op_name="test_op",
                    task_desc="test task description",
                    dsl="triton",
                    backend="cuda",
                    arch="a100",
                    config=config
                )

    @patch('ai_kernel_generator.core.agent.designer.extract_function_details')
    def test_designer_init_swft_with_api(self, mock_extract_function_details):
        """测试Designer初始化SWFT实现类型时添加API支持"""
        mock_extract_function_details.return_value = {"api": "test api details"}
        
        config = {
            "agent_model_config": {
                "designer": "deepseek_r1_default"
            },
            "docs_dir": {
                "designer": "resources/docs/swft_docs"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.designer.create_step_parser') as mock_parser:
            mock_parser.return_value = Mock()
            mock_parser.return_value.get_format_instructions.return_value = "test format instructions"
            
            designer = Designer(
                op_name="test_op",
                task_desc="test task description",
                dsl="swft",
                backend="ascend",
                arch="ascend310p3",
                config=config
            )
            
            assert "supported_compute_api" in designer.base_doc

    @patch('ai_kernel_generator.core.agent.designer.extract_function_details')
    def test_designer_init_swft_api_extraction_failure(self, mock_extract_function_details):
        """测试Designer初始化SWFT时API提取失败"""
        mock_extract_function_details.side_effect = Exception("API extraction failed")
        
        config = {
            "agent_model_config": {
                "designer": "deepseek_r1_default"
            },
            "docs_dir": {
                "designer": "resources/docs/swft_docs"
            }
        }
        
        with patch('ai_kernel_generator.core.agent.designer.create_step_parser') as mock_parser:
            mock_parser.return_value = Mock()
            mock_parser.return_value.get_format_instructions.return_value = "test format instructions"
            
            designer = Designer(
                op_name="test_op",
                task_desc="test task description",
                dsl="swft",
                backend="ascend",
                arch="ascend310p3",
                config=config
            )
            
            # 应该不会抛出异常，但supported_compute_api可能不在base_doc中
            assert True  # 如果没有抛出异常，测试通过