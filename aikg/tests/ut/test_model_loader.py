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
import os
from unittest.mock import Mock, patch, mock_open, MagicMock
import yaml
from ai_kernel_generator.core.llm.model_loader import create_model, CONFIG_PATH


class TestModelLoader:
    """测试LLM模型加载器"""

    def test_create_model_default(self):
        """测试创建默认模型"""
        # 由于需要配置文件，这里主要测试错误路径
        with patch('os.path.exists', return_value=False):
            with pytest.raises(FileNotFoundError):
                create_model()

    def test_create_model_invalid_preset(self, tmp_path):
        """测试创建无效预设的模型"""
        # 创建一个临时配置文件
        config_content = """
default_preset: "test_preset"
test_preset:
  api_base: "http://test.api"
  model: "test_model"
  api_key_env: "TEST_API_KEY"
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        # 设置环境变量
        os.environ["TEST_API_KEY"] = "test_key"
        
        # 尝试创建不存在的预设
        with pytest.raises(ValueError, match="预设 'nonexistent_preset' 未找到"):
            create_model(name="nonexistent_preset", config_path=str(config_file))
        
        # 清理环境变量
        del os.environ["TEST_API_KEY"]

    def test_create_model_missing_config_file(self):
        """测试缺少配置文件时创建模型"""
        with pytest.raises(FileNotFoundError):
            create_model(config_path="/nonexistent/path/to/config.yaml")

    @patch('ai_kernel_generator.core.llm.model_loader.ChatOllama')
    def test_create_ollama_model(self, mock_chat_ollama):
        """测试创建Ollama模型"""
        # 创建一个临时配置文件
        config_content = """
ollama_test_model:
  model: "test_model"
  temperature: 0.7
"""
        with patch('ai_kernel_generator.core.llm.model_loader.CONFIG_PATH', new=MagicMock()):
            with patch('builtins.open', mock_open(read_data=config_content)):
                with patch('yaml.safe_load', return_value=yaml.safe_load(config_content)):
                    # 模拟配置文件存在
                    with patch('os.path.exists', return_value=True):
                        model = create_model(name="ollama_test_model")
                        # 验证是否创建了ChatOllama实例
                        mock_chat_ollama.assert_called_once()

    @patch('ai_kernel_generator.core.llm.model_loader.ChatDeepSeek')
    def test_create_deepseek_model(self, mock_chat_deepseek):
        """测试创建DeepSeek模型"""
        # 创建一个临时配置文件
        config_content = """
deepseek_test_model:
  api_base: "http://test.api"
  model: "test_model"
  api_key_env: "TEST_API_KEY"
"""
        # 设置环境变量
        os.environ["TEST_API_KEY"] = "test_key"
        
        with patch('ai_kernel_generator.core.llm.model_loader.CONFIG_PATH', new=MagicMock()):
            with patch('builtins.open', mock_open(read_data=config_content)):
                with patch('yaml.safe_load', return_value=yaml.safe_load(config_content)):
                    # 模拟配置文件存在
                    with patch('os.path.exists', return_value=True):
                        model = create_model(name="deepseek_test_model")
                        # 验证是否创建了ChatDeepSeek实例
                        mock_chat_deepseek.assert_called_once()
        
        # 清理环境变量
        del os.environ["TEST_API_KEY"]

    def test_create_model_missing_api_key_env(self, tmp_path):
        """测试缺少API密钥环境变量配置时创建模型"""
        # 创建一个临时配置文件
        config_content = """
test_model:
  api_base: "http://test.api"
  model: "test_model"
  # 缺少api_key_env
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        with pytest.raises(ValueError, match="未配置 api_key_env"):
            create_model(name="test_model", config_path=str(config_file))

    def test_create_model_missing_api_key(self, tmp_path):
        """测试缺少API密钥时创建模型"""
        # 创建一个临时配置文件
        config_content = """
test_model:
  api_base: "http://test.api"
  model: "test_model"
  api_key_env: "TEST_API_KEY"
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(config_content)
        
        # 确保环境变量未设置
        if "TEST_API_KEY" in os.environ:
            del os.environ["TEST_API_KEY"]
        
        with pytest.raises(ValueError, match="API密钥未找到"):
            create_model(name="test_model", config_path=str(config_file))

    @patch('ai_kernel_generator.core.llm.model_loader.ChatOllama')
    def test_create_ollama_model_with_env_override(self, mock_chat_ollama):
        """测试使用环境变量覆盖API基础URL创建Ollama模型"""
        # 创建一个临时配置文件
        config_content = """
ollama_test_model:
  model: "test_model"
"""
        # 设置环境变量
        os.environ["AIKG_OLLAMA_API_BASE"] = "http://custom.ollama.api"
        
        with patch('ai_kernel_generator.core.llm.model_loader.CONFIG_PATH', new=MagicMock()):
            with patch('builtins.open', mock_open(read_data=config_content)):
                with patch('yaml.safe_load', return_value=yaml.safe_load(config_content)):
                    # 模拟配置文件存在
                    with patch('os.path.exists', return_value=True):
                        model = create_model(name="ollama_test_model")
                        # 验证是否创建了ChatOllama实例
                        mock_chat_ollama.assert_called_once()
        
        # 清理环境变量
        del os.environ["AIKG_OLLAMA_API_BASE"]