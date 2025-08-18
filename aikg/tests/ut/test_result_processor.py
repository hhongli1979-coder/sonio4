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
from unittest.mock import Mock, patch
from ai_kernel_generator.utils.result_processor import ResultProcessor
from ai_kernel_generator.utils.common_utils import ParserFactory
from ai_kernel_generator.core.trace import Trace


class TestResultProcessor:
    """测试结果处理器"""

    def test_parse_and_update_code_no_parser(self):
        """测试没有解析器时的代码解析和更新"""
        task_info = {}
        result = '{"code": "test code"}'
        
        # 创建一个模拟的trace对象
        trace = Mock(spec=Trace)
        
        success = ResultProcessor.parse_and_update_code(
            agent_name="designer",
            result=result,
            task_info=task_info,
            agent_parser=None,  # 没有解析器
            trace=trace
        )
        
        assert success is False
        assert len(task_info) == 0

    def test_parse_and_update_code_empty_result(self):
        """测试空结果时的代码解析和更新"""
        task_info = {}
        parser = Mock()
        
        # 创建一个模拟的trace对象
        trace = Mock(spec=Trace)
        
        success = ResultProcessor.parse_and_update_code(
            agent_name="designer",
            result="",  # 空结果
            task_info=task_info,
            agent_parser=parser,
            trace=trace
        )
        
        assert success is False
        assert len(task_info) == 0

    def test_parse_and_update_code_single_field(self):
        """测试单字段的代码解析和更新"""
        task_info = {}
        
        # 创建一个模拟的解析器
        class MockParsedResult:
            def __init__(self):
                self.code = "test code"
        
        # 创建一个模拟的trace对象
        trace = Mock(spec=Trace)
        trace.save_parsed_code = Mock()
        
        with patch.object(ParserFactory, 'robust_parse', return_value=MockParsedResult()):
            parser = Mock()
            
            success = ResultProcessor.parse_and_update_code(
                agent_name="designer",
                result='{"code": "test code"}',
                task_info=task_info,
                agent_parser=parser,
                trace=trace,
                agent_info={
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
            )
            
            assert success is True
            assert "designer_code" in task_info
            assert task_info["designer_code"] == "test code"

    def test_parse_and_update_code_multiple_fields(self):
        """测试多字段的代码解析和更新"""
        task_info = {}
        
        # 创建一个模拟的解析器
        class MockParsedResult:
            def __init__(self):
                self.code = "test code"
                self.explanation = "test explanation"
        
        # 创建一个模拟的trace对象
        trace = Mock(spec=Trace)
        trace.save_parsed_code = Mock()
        
        with patch.object(ParserFactory, 'robust_parse', return_value=MockParsedResult()):
            parser = Mock()
            
            success = ResultProcessor.parse_and_update_code(
                agent_name="designer",
                result='{"code": "test code", "explanation": "test explanation"}',
                task_info=task_info,
                agent_parser=parser,
                trace=trace,
                agent_info={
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
                    }
                }
            )
            
            assert success is True
            assert "designer_code" in task_info
            assert task_info["designer_code"] == "test code"
            assert "designer_explanation" in task_info
            assert task_info["designer_explanation"] == "test explanation"

    def test_parse_and_update_code_no_code_field(self):
        """测试没有code字段的代码解析和更新"""
        task_info = {}
        
        # 创建一个模拟的解析器
        class MockParsedResult:
            def __init__(self):
                self.explanation = "test explanation"
        
        # 创建一个模拟的trace对象
        trace = Mock(spec=Trace)
        trace.save_parsed_code = Mock()
        
        with patch.object(ParserFactory, 'robust_parse', return_value=MockParsedResult()):
            parser = Mock()
            
            success = ResultProcessor.parse_and_update_code(
                agent_name="designer",
                result='{"explanation": "test explanation"}',
                task_info=task_info,
                agent_parser=parser,
                trace=trace,
                agent_info={
                    "designer": {
                        "output_format": {
                            "parser_definition": {
                                "output_fields": {
                                    "explanation": {
                                        "field_type": "str",
                                        "mandatory": False
                                    }
                                }
                            }
                        }
                    }
                }
            )
            
            assert success is False  # 应该失败，因为没有code字段

    def test_update_verifier_result_true(self):
        """测试更新verifier结果为True"""
        task_info = {}
        
        ResultProcessor.update_verifier_result(
            result="True",
            error_log="",
            task_info=task_info
        )
        
        assert task_info["verifier_result"] is True
        assert task_info["verifier_error"] == ""

    def test_update_verifier_result_false(self):
        """测试更新verifier结果为False"""
        task_info = {}
        
        ResultProcessor.update_verifier_result(
            result="False",
            error_log="test error",
            task_info=task_info
        )
        
        assert task_info["verifier_result"] is False
        assert task_info["verifier_error"] == "test error"

    def test_update_verifier_result_with_profile(self):
        """测试更新verifier结果包含性能数据"""
        task_info = {}
        profile_res = (1.0, 2.0, 3.0)
        
        ResultProcessor.update_verifier_result(
            result="True",
            error_log="",
            task_info=task_info,
            profile_res=profile_res
        )
        
        assert task_info["verifier_result"] is True
        assert task_info["profile_res"] == profile_res

    def test_get_agent_parser_cache_hit(self):
        """测试缓存命中的agent解析器获取"""
        agent_parsers = {
            "designer": Mock()  # 已缓存的解析器
        }
        
        parser = ResultProcessor.get_agent_parser(
            agent_name="designer",
            workflow_config_path="/path/to/workflow.yaml",
            agent_parsers=agent_parsers
        )
        
        assert parser == agent_parsers["designer"]

    def test_parse_conductor_decision_success(self):
        """测试成功解析Conductor决策"""
        # 创建一个模拟的解析器
        class MockParsedResult:
            def __init__(self):
                self.decision = "coder"
                self.suggestion = "test suggestion"
        
        parser = Mock()
        parser.parse.return_value = MockParsedResult()
        
        decision, suggestion = ResultProcessor.parse_conductor_decision(
            content='{"decision": "coder", "suggestion": "test suggestion"}',
            conductor_parser=parser,
            valid_next_agents={"coder", "designer"}
        )
        
        assert decision == "coder"
        assert suggestion == "test suggestion"

    def test_parse_conductor_decision_invalid_decision(self):
        """测试解析无效的Conductor决策"""
        # 创建一个模拟的解析器
        class MockParsedResult:
            def __init__(self):
                self.decision = "invalid_agent"
                self.suggestion = "test suggestion"
        
        parser = Mock()
        parser.parse.return_value = MockParsedResult()
        
        decision, suggestion = ResultProcessor.parse_conductor_decision(
            content='{"decision": "invalid_agent", "suggestion": "test suggestion"}',
            conductor_parser=parser,
            valid_next_agents={"coder", "designer"}
        )
        
        assert decision is None  # 无效决策应该返回None
        assert suggestion == "test suggestion"