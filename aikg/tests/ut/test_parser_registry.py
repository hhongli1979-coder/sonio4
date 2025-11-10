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
import tempfile
from pathlib import Path
from ai_kernel_generator.utils.parser_registry import create_step_parser, create_conductor_parser, _convert_to_internal_format


class TestParserRegistry:
    """测试解析器注册"""

    def test_convert_to_internal_format_simple(self):
        """测试简单格式转换为内部格式"""
        parser_definition = {
            'output_fields': {
                'code': 'str',
                'explanation': 'str'
            }
        }
        
        internal_format = _convert_to_internal_format(parser_definition)
        
        assert 'output_fields' in internal_format
        assert len(internal_format['output_fields']) == 2
        assert internal_format['output_fields']['code']['field_type'] == 'str'
        assert internal_format['output_fields']['code']['mandatory'] is True
        assert internal_format['output_fields']['explanation']['field_type'] == 'str'
        assert internal_format['output_fields']['explanation']['mandatory'] is True

    def test_convert_to_internal_format_detailed(self):
        """测试详细格式转换为内部格式"""
        parser_definition = {
            'output_fields': {
                'code': {
                    'field_type': 'str',
                    'mandatory': True,
                    'field_description': 'Generated code'
                },
                'explanation': {
                    'field_type': 'str',
                    'mandatory': False,
                    'field_description': 'Code explanation'
                }
            }
        }
        
        internal_format = _convert_to_internal_format(parser_definition)
        
        assert 'output_fields' in internal_format
        assert len(internal_format['output_fields']) == 2
        assert internal_format['output_fields']['code']['field_type'] == 'str'
        assert internal_format['output_fields']['code']['mandatory'] is True
        assert internal_format['output_fields']['code']['field_description'] == 'Generated code'
        assert internal_format['output_fields']['explanation']['field_type'] == 'str'
        assert internal_format['output_fields']['explanation']['mandatory'] is False
        assert internal_format['output_fields']['explanation']['field_description'] == 'Code explanation'

    def test_create_conductor_parser(self):
        """测试创建Conductor解析器"""
        parser = create_conductor_parser()
        
        # 检查解析器是否正确创建
        assert parser is not None
        assert hasattr(parser, 'pydantic_object')
        
        # 检查解析器的字段
        model = parser.pydantic_object
        assert 'decision' in model.model_fields
        assert 'suggestion' in model.model_fields

    def test_create_step_parser_no_output_format(self, tmp_path):
        """测试为没有输出格式的步骤创建解析器"""
        # 创建一个临时的workflow配置文件
        workflow_content = """
agent_info:
  designer:
    # 没有output_format配置
    possible_next_agent: [coder]
start_agent: designer
limitation_info:
  required:
    max_step: 20
"""
        workflow_file = tmp_path / "test_workflow.yaml"
        workflow_file.write_text(workflow_content)
        
        parser = create_step_parser("designer", str(workflow_file))
        assert parser is None

    def test_create_step_parser_no_parser_definition(self, tmp_path):
        """测试为没有解析器定义的步骤创建解析器"""
        # 创建一个临时的workflow配置文件
        workflow_content = """
agent_info:
  designer:
    possible_next_agent: [coder]
    output_format:
      parser_name: designer_parser
      # 没有parser_definition
start_agent: designer
limitation_info:
  required:
    max_step: 20
"""
        workflow_file = tmp_path / "test_workflow.yaml"
        workflow_file.write_text(workflow_content)
        
        parser = create_step_parser("designer", str(workflow_file))
        assert parser is None

    def test_create_step_parser_invalid_workflow_file(self):
        """测试为无效的工作流文件创建解析器"""
        with pytest.raises(FileNotFoundError):
            create_step_parser("designer", "/nonexistent/path/to/workflow.yaml")

    def test_create_step_parser_missing_agent_info(self, tmp_path):
        """测试为缺少agent_info的工作流文件创建解析器"""
        # 创建一个临时的无效workflow配置文件
        workflow_content = """
start_agent: designer
limitation_info:
  required:
    max_step: 20
"""
        workflow_file = tmp_path / "invalid_workflow.yaml"
        workflow_file.write_text(workflow_content)
        
        with pytest.raises(ValueError, match="No 'agent_info' found in workflow config"):
            create_step_parser("designer", str(workflow_file))