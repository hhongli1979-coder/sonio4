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
import yaml
import os
from ai_kernel_generator.core.agent.conductor import Conductor


class TestConductor:
    """测试Conductor类"""

    def test_conductor_init_success(self):
        """测试Conductor成功初始化"""
        config = {
            "agent_model_config": {
                "conductor": "deepseek_r1_default"
            },
            "log_dir": "/test/log/dir"
        }
        
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test workflow content")):
                with patch('yaml.safe_load', return_value={
                    'agent_info': {
                        'designer': {'possible_next_agent': ['coder']},
                        'coder': {'possible_next_agent': ['verifier']},
                        'verifier': {'possible_next_agent': ['finish']}
                    },
                    'limitation_info': {'required': {'max_step': 20}},
                    'start_agent': 'designer',
                    'max_step': 20,
                    'repeat_limits': {},
                    'agent_next_mapping': {
                        'designer': {'coder'},
                        'coder': {'verifier'},
                        'verifier': {'finish'}
                    },
                    'mandatory_llm_analysis': []
                }):
                    conductor = Conductor(
                        op_name="test_op",
                        task_desc="test task description",
                        task_id="test_task",
                        dsl="triton",
                        framework="torch",
                        arch="a100",
                        workflow_config_path="/test/workflow/path",
                        config=config
                    )
                    
                    assert conductor.op_name == "test_op"
                    assert conductor.task_desc == "test task description"
                    assert conductor.task_id == "test_task"
                    assert conductor.dsl == "triton"
                    assert conductor.framework == "torch"
                    assert conductor.arch == "a100"

    def test_conductor_init_missing_config(self):
        """测试缺少配置时的Conductor初始化"""
        with pytest.raises(ValueError, match="config is required for Conductor"):
            Conductor(
                op_name="test_op",
                task_desc="test task description",
                task_id="test_task",
                dsl="triton",
                framework="torch",
                arch="a100"
            )

    def test_conductor_init_missing_workflow_config(self):
        """测试缺少工作流配置时的Conductor初始化"""
        config = {
            "agent_model_config": {
                "conductor": "deepseek_r1_default"
            },
            "log_dir": "/test/log/dir"
        }
        
        with pytest.raises(ValueError, match="workflow_config_path is required for Conductor"):
            conductor = Conductor(
                op_name="test_op",
                task_desc="test task description",
                task_id="test_task",
                dsl="triton",
                framework="torch",
                arch="a100",
                config=config
            )

    def test_conductor_set_task_info(self):
        """测试设置任务信息"""
        config = {
            "agent_model_config": {
                "conductor": "deepseek_r1_default"
            },
            "log_dir": "/test/log/dir"
        }
        
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test workflow content")):
                with patch('yaml.safe_load', return_value={
                    'agent_info': {
                        'designer': {'possible_next_agent': ['coder']},
                        'coder': {'possible_next_agent': ['verifier']},
                        'verifier': {'possible_next_agent': ['finish']}
                    },
                    'limitation_info': {'required': {'max_step': 20}},
                    'start_agent': 'designer',
                    'max_step': 20,
                    'repeat_limits': {},
                    'agent_next_mapping': {
                        'designer': {'coder'},
                        'coder': {'verifier'},
                        'verifier': {'finish'}
                    },
                    'mandatory_llm_analysis': []
                }):
                    conductor = Conductor(
                        op_name="test_op",
                        task_desc="test task description",
                        task_id="test_task",
                        dsl="triton",
                        framework="torch",
                        arch="a100",
                        workflow_config_path="/test/workflow/path",
                        config=config
                    )
                    
                    base_doc = {
                        "api_docs": "test api docs",
                        "dsl_basic_docs": "test dsl docs"
                    }
                    
                    conductor.set_task_info(base_doc)
                    
                    assert "op_name" in conductor.task_info
                    assert "task_id" in conductor.task_info
                    assert "api_docs" in conductor.task_info
                    assert "dsl_basic_docs" in conductor.task_info

    def test_conductor_get_agent_history(self):
        """测试获取agent历史记录"""
        config = {
            "agent_model_config": {
                "conductor": "deepseek_r1_default"
            },
            "log_dir": "/test/log/dir"
        }
        
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test workflow content")):
                with patch('yaml.safe_load', return_value={
                    'agent_info': {
                        'designer': {'possible_next_agent': ['coder']},
                        'coder': {'possible_next_agent': ['verifier']},
                        'verifier': {'possible_next_agent': ['finish']}
                    },
                    'limitation_info': {'required': {'max_step': 20}},
                    'start_agent': 'designer',
                    'max_step': 20,
                    'repeat_limits': {},
                    'agent_next_mapping': {
                        'designer': {'coder'},
                        'coder': {'verifier'},
                        'verifier': {'finish'}
                    },
                    'mandatory_llm_analysis': []
                }):
                    conductor = Conductor(
                        op_name="test_op",
                        task_desc="test task description",
                        task_id="test_task",
                        dsl="triton",
                        framework="torch",
                        arch="a100",
                        workflow_config_path="/test/workflow/path",
                        config=config
                    )
                    
                    # 添加一些测试记录
                    mock_record1 = Mock()
                    mock_record1.agent_name = "designer"
                    mock_record2 = Mock()
                    mock_record2.agent_name = "coder"
                    conductor.trace.trace_list = [mock_record1, mock_record2]
                    
                    history = conductor.get_agent_history()
                    assert history == ["designer", "coder"]

    def test_conductor_get_current_agent_name(self):
        """测试获取当前agent名称"""
        config = {
            "agent_model_config": {
                "conductor": "deepseek_r1_default"
            },
            "log_dir": "/test/log/dir"
        }
        
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test workflow content")):
                with patch('yaml.safe_load', return_value={
                    'agent_info': {
                        'designer': {'possible_next_agent': ['coder']},
                        'coder': {'possible_next_agent': ['verifier']},
                        'verifier': {'possible_next_agent': ['finish']}
                    },
                    'limitation_info': {'required': {'max_step': 20}},
                    'start_agent': 'designer',
                    'max_step': 20,
                    'repeat_limits': {},
                    'agent_next_mapping': {
                        'designer': {'coder'},
                        'coder': {'verifier'},
                        'verifier': {'finish'}
                    },
                    'mandatory_llm_analysis': []
                }):
                    conductor = Conductor(
                        op_name="test_op",
                        task_desc="test task description",
                        task_id="test_task",
                        dsl="triton",
                        framework="torch",
                        arch="a100",
                        workflow_config_path="/test/workflow/path",
                        config=config
                    )
                    
                    # 测试空历史记录
                    assert conductor.get_current_agent_name() is None
                    
                    # 添加测试记录
                    mock_record = Mock()
                    mock_record.agent_name = "designer"
                    conductor.trace.trace_list = [mock_record]
                    
                    assert conductor.get_current_agent_name() == "designer"

    def test_conductor_get_valid_next_agent(self):
        """测试获取有效的下一个agent"""
        config = {
            "agent_model_config": {
                "conductor": "deepseek_r1_default"
            },
            "log_dir": "/test/log/dir"
        }
        
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test workflow content")):
                with patch('yaml.safe_load', return_value={
                    'agent_info': {
                        'designer': {'possible_next_agent': ['coder']},
                        'coder': {'possible_next_agent': ['verifier']},
                        'verifier': {'possible_next_agent': ['finish']}
                    },
                    'limitation_info': {'required': {'max_step': 20}},
                    'start_agent': 'designer',
                    'max_step': 20,
                    'repeat_limits': {},
                    'agent_next_mapping': {
                        'designer': {'coder', 'verifier'},
                        'coder': {'verifier'},
                        'verifier': {'finish'}
                    },
                    'mandatory_llm_analysis': []
                }):
                    conductor = Conductor(
                        op_name="test_op",
                        task_desc="test task description",
                        task_id="test_task",
                        dsl="triton",
                        framework="torch",
                        arch="a100",
                        workflow_config_path="/test/workflow/path",
                        config=config
                    )
                    
                    # 测试获取designer的下一个agent
                    valid_agents = conductor.get_valid_next_agent("designer")
                    assert valid_agents == {"coder"}

    def test_conductor_record_agent_execution_no_parser(self):
        """测试记录没有解析器的agent执行"""
        config = {
            "agent_model_config": {
                "conductor": "deepseek_r1_default"
            },
            "log_dir": "/test/log/dir"
        }
        
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test workflow content")):
                with patch('yaml.safe_load', return_value={
                    'agent_info': {
                        'verifier': {}  # verifier不需要解析器
                    },
                    'limitation_info': {'required': {'max_step': 20}},
                    'start_agent': 'designer',
                    'max_step': 20,
                    'repeat_limits': {},
                    'agent_next_mapping': {
                        'designer': {'coder'},
                        'coder': {'verifier'},
                        'verifier': {'finish'}
                    },
                    'mandatory_llm_analysis': []
                }):
                    conductor = Conductor(
                        op_name="test_op",
                        task_desc="test task description",
                        task_id="test_task",
                        dsl="triton",
                        framework="torch",
                        arch="a100",
                        workflow_config_path="/test/workflow/path",
                        config=config
                    )
                    
                    # 记录verifier执行结果
                    success = conductor.record_agent_execution(
                        agent_name="verifier",
                        result="True",
                        error_log="",
                        profile_res=(1.0, 2.0, 2.0)
                    )
                    
                    assert success is True
                    assert len(conductor.trace.trace_list) == 1

    def test_conductor_record_agent_execution_with_parser(self):
        """测试记录有解析器的agent执行"""
        config = {
            "agent_model_config": {
                "conductor": "deepseek_r1_default"
            },
            "log_dir": "/tmp/test/log/dir"
        }
        
        # 确保测试目录存在
        os.makedirs("/tmp/test/log/dir", exist_ok=True)
        
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test workflow content")):
                with patch('yaml.safe_load', return_value={
                    'agent_info': {
                        'designer': {
                            'output_format': {
                                'parser_name': 'designer_parser',
                                'parser_definition': {
                                    'output_fields': {
                                        'code': 'str'
                                    }
                                }
                            }
                        }
                    },
                    'limitation_info': {'required': {'max_step': 20}},
                    'start_agent': 'designer',
                    'max_step': 20,
                    'repeat_limits': {},
                    'agent_next_mapping': {
                        'designer': {'coder'},
                        'coder': {'verifier'},
                        'verifier': {'finish'}
                    },
                    'mandatory_llm_analysis': []
                }):
                    conductor = Conductor(
                        op_name="test_op",
                        task_desc="test task description",
                        task_id="test_task",
                        dsl="triton",
                        framework="torch",
                        arch="a100",
                        workflow_config_path="/test/workflow/path",
                        config=config
                    )
                    
                    # 创建一个模拟的解析器
                    mock_parser = Mock()
                    
                    # 直接设置agent_info，绕过工作流配置加载
                    conductor.agent_info = {
                        'designer': {
                            'output_format': {
                                'parser_definition': {
                                    'output_fields': {
                                        'code': 'str'
                                    }
                                }
                            }
                        }
                    }
                    
                    with patch('ai_kernel_generator.utils.common_utils.ParserFactory.robust_parse') as mock_robust_parse:
                        mock_parsed_result = Mock()
                        mock_parsed_result.code = "test code"
                        mock_robust_parse.return_value = mock_parsed_result
                        
                        # 记录designer执行结果
                        success = conductor.record_agent_execution(
                            agent_name="designer",
                            result='{"code": "test code"}'
                        )
                        
                        assert success is True
                        assert len(conductor.trace.trace_list) == 1

    def test_conductor_get_next_agent_no_trace(self):
        """测试没有trace记录时获取下一个agent"""
        config = {
            "agent_model_config": {
                "conductor": "deepseek_r1_default"
            },
            "log_dir": "/test/log/dir"
        }
        
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test workflow content")):
                with patch('yaml.safe_load', return_value={
                    'agent_info': {
                        'designer': {'possible_next_agent': ['coder']},
                        'coder': {'possible_next_agent': ['verifier']},
                        'verifier': {'possible_next_agent': ['finish']}
                    },
                    'limitation_info': {'required': {'max_step': 20}},
                    'start_agent': 'designer',
                    'max_step': 20,
                    'repeat_limits': {},
                    'agent_next_mapping': {
                        'designer': {'coder'},
                        'coder': {'verifier'},
                        'verifier': {'finish'}
                    },
                    'mandatory_llm_analysis': []
                }):
                    conductor = Conductor(
                        op_name="test_op",
                        task_desc="test task description",
                        task_id="test_task",
                        dsl="triton",
                        framework="torch",
                        arch="a100",
                        workflow_config_path="/test/workflow/path",
                        config=config
                    )
                    
                    # 应该抛出异常，因为没有trace记录
                    with pytest.raises(ValueError, match="get_next_agent"):
                        # 使用asyncio.run来运行异步方法
                        import asyncio
                        asyncio.run(conductor.get_next_agent())