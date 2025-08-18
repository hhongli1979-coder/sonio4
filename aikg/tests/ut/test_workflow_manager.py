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
import os
from pathlib import Path
from ai_kernel_generator.utils.workflow_manager import WorkflowManager


class TestWorkflowManager:
    """测试工作流管理器"""

    def test_resolve_workflow_config_path_none(self):
        """测试解析None工作流配置路径"""
        # 这应该返回默认配置路径
        path = WorkflowManager.resolve_workflow_config_path(None)
        assert "config" in path
        assert path.endswith(".yaml")

    def test_resolve_workflow_config_path_filename(self):
        """测试解析文件名工作流配置路径"""
        path = WorkflowManager.resolve_workflow_config_path("test_workflow")
        assert "config" in path
        assert path.endswith("test_workflow.yaml")

    def test_resolve_workflow_config_path_relative_path(self):
        """测试解析相对路径工作流配置路径"""
        path = WorkflowManager.resolve_workflow_config_path("config/test_workflow.yaml")
        assert path.endswith("config/test_workflow.yaml")

    def test_resolve_workflow_config_path_absolute_path(self):
        """测试解析绝对路径工作流配置路径"""
        absolute_path = "/absolute/path/to/test_workflow.yaml"
        path = WorkflowManager.resolve_workflow_config_path(absolute_path)
        assert path == absolute_path

    def test_load_workflow_config_file_not_found(self):
        """测试加载不存在的工作流配置文件"""
        with pytest.raises(FileNotFoundError):
            WorkflowManager.load_workflow_config("/nonexistent/path/to/workflow.yaml")

    def test_load_workflow_config_invalid_yaml(self, tmp_path):
        """测试加载无效YAML格式的工作流配置文件"""
        # 创建一个包含无效YAML的配置文件
        invalid_yaml_content = """
agent_info:
  designer:
    possible_next_agent: [coder]
  invalid_indent: value
"""
        yaml_file = tmp_path / "invalid_workflow.yaml"
        yaml_file.write_text(invalid_yaml_content)
        
        with pytest.raises(Exception):  # yaml.safe_load会抛出具体的YAML错误
            WorkflowManager.load_workflow_config(str(yaml_file))

    def test_load_workflow_config_missing_agent_info(self, tmp_path):
        """测试加载缺少agent_info的工作流配置文件"""
        yaml_content = """
start_agent: designer
limitation_info:
  required:
    max_step: 20
"""
        yaml_file = tmp_path / "missing_agent_info.yaml"
        yaml_file.write_text(yaml_content)
        
        with pytest.raises(ValueError, match="No 'agent_info' found in workflow config"):
            WorkflowManager.load_workflow_config(str(yaml_file))

    def test_load_workflow_config_missing_max_step(self, tmp_path):
        """测试加载缺少max_step的工作流配置文件"""
        yaml_content = """
agent_info:
  designer:
    possible_next_agent: [coder]
start_agent: designer
limitation_info:
  required:
    # missing max_step
"""
        yaml_file = tmp_path / "missing_max_step.yaml"
        yaml_file.write_text(yaml_content)
        
        with pytest.raises(ValueError, match="Missing required setting 'max_step'"):
            WorkflowManager.load_workflow_config(str(yaml_file))

    def test_load_workflow_config_missing_start_agent(self, tmp_path):
        """测试加载缺少start_agent的工作流配置文件"""
        yaml_content = """
agent_info:
  designer:
    possible_next_agent: [coder]
limitation_info:
  required:
    max_step: 20
"""
        yaml_file = tmp_path / "missing_start_agent.yaml"
        yaml_file.write_text(yaml_content)
        
        with pytest.raises(ValueError, match="Missing required 'start_agent'"):
            WorkflowManager.load_workflow_config(str(yaml_file))

    def test_initialize_task_info_fields_basic(self):
        """测试基本任务信息字段初始化"""
        agent_info = {
            "designer": {
                "output_format": {
                    "parser_definition": {
                        "output_fields": {
                            "code": {
                                "field_type": "str",
                                "mandatory": True
                            }
                        }
                    }
                }
            }
        }
        
        task_info = WorkflowManager.initialize_task_info_fields(
            agent_info=agent_info,
            op_name="test_op",
            task_id="test_task",
            dsl="triton",
            task_desc="test description"
        )
        
        # 检查基本字段
        assert task_info["op_name"] == "test_op"
        assert task_info["task_id"] == "test_task"
        assert task_info["dsl"] == "triton"
        assert task_info["task_desc"] == "test description"
        
        # 检查从agent_info生成的字段
        assert "designer_code" in task_info
        
        # 检查verifier特殊字段
        assert task_info["verifier_result"] is False
        assert task_info["verifier_error"] == ""

    def test_initialize_task_info_fields_multiple_fields(self):
        """测试多字段任务信息初始化"""
        agent_info = {
            "designer": {
                "output_format": {
                    "parser_definition": {
                        "output_fields": {
                            "code": {
                                "field_type": "str",
                                "mandatory": True
                            },
                            "explanation": {
                                "field_type": "str",
                                "mandatory": False
                            }
                        }
                    }
                }
            },
            "coder": {
                "output_format": {
                    "parser_definition": {
                        "output_fields": {
                            "code": {
                                "field_type": "str",
                                "mandatory": True
                            }
                        }
                    }
                }
            }
        }
        
        task_info = WorkflowManager.initialize_task_info_fields(
            agent_info=agent_info,
            op_name="test_op",
            task_id="test_task",
            dsl="triton"
        )
        
        # 检查多个字段
        assert "designer_code" in task_info
        assert "designer_explanation" in task_info
        assert "coder_code" in task_info

    def test_initialize_task_info_fields_with_base_doc(self):
        """测试带基础文档的任务信息初始化"""
        agent_info = {
            "designer": {
                "output_format": {
                    "parser_definition": {
                        "output_fields": {
                            "code": {
                                "field_type": "str",
                                "mandatory": True
                            }
                        }
                    }
                }
            }
        }
        
        base_doc = {
            "api_docs": "test api docs",
            "dsl_basic_docs": "test dsl docs"
        }
        
        task_info = WorkflowManager.initialize_task_info_fields(
            agent_info=agent_info,
            op_name="test_op",
            task_id="test_task",
            dsl="triton",
            base_doc=base_doc
        )
        
        # 检查基础文档字段被正确添加
        assert task_info["api_docs"] == "test api docs"
        assert task_info["dsl_basic_docs"] == "test dsl docs"