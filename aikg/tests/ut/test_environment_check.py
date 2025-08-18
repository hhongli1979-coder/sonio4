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
from ai_kernel_generator.utils.environment_check import check_env, _check_llm_api, _load_llm_config


class TestEnvironmentCheck:
    """测试环境检查工具"""

    @patch('importlib.import_module')
    def test_check_env_success(self, mock_import):
        """测试环境检查成功"""
        # 模拟所有导入都成功
        mock_import.return_value = Mock()
        
        with patch('subprocess.run') as mock_subprocess:
            # 模拟nvidia-smi成功
            mock_subprocess.return_value.returncode = 0
            
            with patch('ai_kernel_generator.utils.environment_check._check_llm_api', return_value=True):
                result = check_env(
                    framework="torch",
                    backend="cuda",
                    dsl="triton",
                    config={"agent_model_config": {"designer": "deepseek_r1_default"}}
                )
                
                assert result is True

    @patch('importlib.import_module')
    def test_check_env_missing_base_package(self, mock_import):
        """测试缺少基础包的环境检查"""
        # 模拟导入numpy失败
        def import_side_effect(name):
            if name == 'numpy':
                raise ImportError("No module named 'numpy'")
            return Mock()
        
        mock_import.side_effect = import_side_effect
        
        with patch('ai_kernel_generator.utils.environment_check._check_llm_api', return_value=True):
            result = check_env(
                framework="torch",
                backend="cuda",
                dsl="triton"
            )
            
            # 应该返回False，因为缺少基础包
            # 注意：实际输出可能因实现而异
            assert result is False

    @patch('importlib.import_module')
    def test_check_env_missing_framework(self, mock_import):
        """测试缺少框架的环境检查"""
        # 模拟导入torch失败
        def import_side_effect(name):
            if name == 'torch':
                raise ImportError("No module named 'torch'")
            return Mock()
        
        mock_import.side_effect = import_side_effect
        
        with patch('ai_kernel_generator.utils.environment_check._check_llm_api', return_value=True):
            result = check_env(
                framework="torch",
                backend="cuda",
                dsl="triton"
            )
            
            # 应该返回False，因为缺少框架
            assert result is False

    @patch('importlib.import_module')
    def test_check_env_missing_dsl(self, mock_import):
        """测试缺少DSL的环境检查"""
        # 模拟导入triton失败
        def import_side_effect(name):
            if name == 'triton':
                raise ImportError("No module named 'triton'")
            return Mock()
        
        mock_import.side_effect = import_side_effect
        
        with patch('ai_kernel_generator.utils.environment_check._check_llm_api', return_value=True):
            result = check_env(
                framework="torch",
                backend="cuda",
                dsl="triton"
            )
            
            # 应该返回False，因为缺少DSL
            assert result is False

    @patch('importlib.import_module')
    def test_check_env_nvidia_smi_not_found(self, mock_import):
        """测试找不到nvidia-smi的环境检查"""
        # 模拟所有导入都成功
        mock_import.return_value = Mock()
        
        with patch('subprocess.run') as mock_subprocess:
            # 模拟nvidia-smi命令未找到
            mock_subprocess.side_effect = FileNotFoundError("No such file or directory")
            
            with patch('ai_kernel_generator.utils.environment_check._check_llm_api', return_value=True):
                result = check_env(
                    framework="torch",
                    backend="cuda",
                    dsl="triton"
                )
                
                # 应该返回False，因为找不到nvidia-smi
                assert result is False

    def test_load_llm_config_file_not_found(self):
        """测试加载不存在的LLM配置文件"""
        with patch('pathlib.Path.exists', return_value=False):
            config = _load_llm_config()
            assert config is None

    def test_load_llm_config_success(self):
        """测试成功加载LLM配置文件"""
        test_config = {
            "deepseek_r1_default": {
                "api_base": "http://test.api",
                "model": "test_model",
                "api_key_env": "TEST_API_KEY"
            }
        }
        
        with patch('pathlib.Path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data=json.dumps(test_config))):
                with patch('yaml.safe_load', return_value=test_config):
                    config = _load_llm_config()
                    assert config is not None
                    assert "deepseek_r1_default" in config

    def test_check_llm_api_no_config(self):
        """测试没有配置时的LLM API检查"""
        result = _check_llm_api()
        assert result is True  # 应该返回True，因为跳过了检查

    def test_check_llm_api_with_config_missing_model(self):
        """测试配置中缺少模型时的LLM API检查"""
        config = {
            "agent_model_config": {
                "designer": "nonexistent_model"  # 不存在的模型
            }
        }
        
        llm_config = {
            "deepseek_r1_default": {
                "api_base": "http://test.api",
                "model": "test_model",
                "api_key_env": "TEST_API_KEY"
            }
        }
        
        with patch('ai_kernel_generator.utils.environment_check._load_llm_config', return_value=llm_config):
            result = _check_llm_api(config=config)
            assert result is False  # 应该返回False，因为模型不存在

    @patch('requests.get')
    @patch('requests.post')
    def test_check_llm_api_connection_success(self, mock_post, mock_get):
        """测试LLM API连接成功"""
        config = {
            "agent_model_config": {
                "designer": "deepseek_r1_default"
            }
        }
        
        llm_config = {
            "deepseek_r1_default": {
                "api_base": "http://test.api",
                "model": "test_model",
                "api_key_env": "TEST_API_KEY"
            }
        }
        
        # 模拟GET请求成功
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        mock_post.side_effect = Exception("Should not be called")
        
        with patch('ai_kernel_generator.utils.environment_check._load_llm_config', return_value=llm_config):
            with patch('os.getenv', return_value="test_key"):
                result = _check_llm_api(config=config)
                assert result is True

    @patch('requests.get')
    @patch('requests.post')
    def test_check_llm_api_connection_failure(self, mock_post, mock_get):
        """测试LLM API连接失败"""
        config = {
            "agent_model_config": {
                "designer": "deepseek_r1_default"
            }
        }
        
        llm_config = {
            "deepseek_r1_default": {
                "api_base": "http://test.api",
                "model": "test_model",
                "api_key_env": "TEST_API_KEY"
            }
        }
        
        # 模拟所有请求都失败
        mock_get.side_effect = Exception("Connection failed")
        mock_post.side_effect = Exception("Connection failed")
        
        with patch('ai_kernel_generator.utils.environment_check._load_llm_config', return_value=llm_config):
            with patch('os.getenv', return_value="test_key"):
                result = _check_llm_api(config=config)
                assert result is False

    def test_check_env_for_task_success(self):
        """测试为任务检查环境成功"""
        from ai_kernel_generator.utils.environment_check import check_env_for_task
        
        with patch('ai_kernel_generator.utils.environment_check.check_env', return_value=True):
            try:
                check_env_for_task(
                    framework="torch",
                    backend="cuda",
                    dsl="triton",
                    config={"agent_model_config": {"designer": "deepseek_r1_default"}}
                )
                # 如果没有异常，测试通过
                assert True
            except RuntimeError:
                # 如果抛出异常，测试失败
                assert False, "Should not raise RuntimeError when check_env returns True"

    def test_check_env_for_task_failure(self):
        """测试为任务检查环境失败"""
        from ai_kernel_generator.utils.environment_check import check_env_for_task
        
        with patch('ai_kernel_generator.utils.environment_check.check_env', return_value=False):
            with pytest.raises(RuntimeError, match="环境检查失败"):
                check_env_for_task(
                    framework="torch",
                    backend="cuda",
                    dsl="triton",
                    config={"agent_model_config": {"designer": "deepseek_r1_default"}}
                )