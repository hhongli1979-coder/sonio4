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
from ai_kernel_generator.config.config_validator import ConfigValidator, load_config


class TestConfigValidator:
    """测试配置验证器"""

    def test_init_with_valid_config(self, tmp_path):
        """测试使用有效配置初始化"""
        # 创建一个临时配置文件
        config_content = """
agent_model_config:
  designer: deepseek_r1_default
  coder: deepseek_r1_default
  verifier: deepseek_r1_default
log_dir: ~/tmp
docs_dir:
  designer: resources/docs/triton_docs
  coder: resources/docs/triton_docs
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        assert validator.config is not None

    def test_validate_llm_models_success(self, tmp_path):
        """测试LLM模型验证成功"""
        config_content = """
agent_model_config:
  designer: deepseek_r1_default
  coder: deepseek_r1_default
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        # 应该不抛出异常
        validator.validate_llm_models()

    def test_validate_llm_models_invalid_model(self, tmp_path):
        """测试LLM模型验证失败 - 无效模型"""
        config_content = """
agent_model_config:
  designer: invalid_model_name
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        with pytest.raises(ValueError, match="非法的模型名称配置"):
            validator.validate_llm_models()

    def test_validate_llm_models_missing_field(self, tmp_path):
        """测试LLM模型验证失败 - 缺少字段"""
        config_content = """
log_dir: ~/tmp
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        with pytest.raises(ValueError, match="配置文件中缺少 agent_model_config 字段"):
            validator.validate_llm_models()

    def test_validate_log_dir_success(self, tmp_path):
        """测试日志目录验证成功"""
        config_content = """
log_dir: ~/tmp
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        validator.validate_log_dir()
        assert "log_dir" in validator.config

    def test_validate_log_dir_missing_field(self, tmp_path):
        """测试日志目录验证失败 - 缺少字段"""
        config_content = """
agent_model_config:
  designer: deepseek_r1_default
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        with pytest.raises(ValueError, match="配置文件中缺少 log_dir 字段"):
            validator.validate_log_dir()

    def test_validate_docs_dir_success(self, tmp_path):
        """测试文档目录验证成功"""
        # 创建模拟的文档目录结构
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        
        config_content = f"""
docs_dir:
  designer: {docs_dir}
  coder: {docs_dir}
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        # 应该不抛出异常
        validator.validate_docs_dir()

    def test_validate_docs_dir_missing_field(self, tmp_path):
        """测试文档目录验证失败 - 缺少字段"""
        config_content = """
log_dir: ~/tmp
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        with pytest.raises(ValueError, match="配置文件中缺少 docs_dir 字段"):
            validator.validate_docs_dir()

    def test_validate_docs_dir_invalid_type(self, tmp_path):
        """测试文档目录验证失败 - 无效类型"""
        config_content = """
docs_dir: invalid_type
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        with pytest.raises(ValueError, match="docs_dir 必须是一个字典"):
            validator.validate_docs_dir()

    def test_validate_docs_dir_nonexistent_path(self, tmp_path):
        """测试文档目录验证失败 - 不存在的路径"""
        nonexistent_path = "/nonexistent/path"
        
        config_content = f"""
docs_dir:
  designer: {nonexistent_path}
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        with pytest.raises(ValueError, match="docs_dir 中 designer 指定的目录不存在"):
            validator.validate_docs_dir()

    def test_validate_all_success(self, tmp_path):
        """测试整体验证成功"""
        # 创建模拟的文档目录
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        
        config_content = f"""
agent_model_config:
  designer: deepseek_r1_default
  coder: deepseek_r1_default
log_dir: ~/tmp
docs_dir:
  designer: {docs_dir}
  coder: {docs_dir}
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        validator = ConfigValidator(str(config_file))
        # 应该不抛出异常
        validator.validate_all()

    def test_load_config_with_path(self, tmp_path):
        """测试通过路径加载配置"""
        config_content = """
agent_model_config:
  designer: deepseek_r1_default
log_dir: ~/tmp
docs_dir:
  designer: resources/docs/triton_docs
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        config = load_config(config_path=str(config_file))
        assert "agent_model_config" in config
        assert "log_dir" in config
        assert "docs_dir" in config

    def test_load_config_with_dsl(self):
        """测试通过DSL加载默认配置"""
        # 注意：这会尝试加载默认配置文件，可能不存在
        with pytest.raises(ValueError, match="No default config found for dsl"):
            load_config(dsl="nonexistent")

    def test_load_config_missing_both(self):
        """测试缺少dsl和config_path参数"""
        with pytest.raises(ValueError, match="No default config found for dsl"):
            load_config()