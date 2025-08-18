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
from ai_kernel_generator.utils.workflow_controller import WorkflowController


class TestWorkflowController:
    """测试工作流控制器"""

    def test_count_consecutive_repeats_empty_history(self):
        """测试空历史记录的连续重复计数"""
        count = WorkflowController.count_consecutive_repeats([], "designer")
        assert count == 0

    def test_count_consecutive_repeats_no_matches(self):
        """测试没有匹配的历史记录"""
        history = ["coder", "verifier", "designer"]
        count = WorkflowController.count_consecutive_repeats(history, "coder")
        assert count == 0

    def test_count_consecutive_repeats_single_match(self):
        """测试单个匹配的历史记录"""
        history = ["designer", "coder", "designer"]
        count = WorkflowController.count_consecutive_repeats(history, "designer")
        assert count == 1

    def test_count_consecutive_repeats_multiple_consecutive_matches(self):
        """测试多个连续匹配的历史记录"""
        history = ["designer", "coder", "verifier", "verifier", "verifier"]
        count = WorkflowController.count_consecutive_repeats(history, "verifier")
        assert count == 3

    def test_count_consecutive_repeats_non_consecutive_matches(self):
        """测试非连续匹配的历史记录"""
        history = ["designer", "coder", "designer", "verifier", "designer"]
        count = WorkflowController.count_consecutive_repeats(history, "designer")
        assert count == 1  # 只计算末尾的连续重复

    def test_count_sequence_repeats_empty_pattern(self):
        """测试空模式的序列重复计数"""
        history = ["designer", "coder", "verifier"]
        count = WorkflowController.count_sequence_repeats(history, [])
        assert count == 0

    def test_count_sequence_repeats_empty_history(self):
        """测试空历史记录的序列重复计数"""
        pattern = ["designer", "coder"]
        count = WorkflowController.count_sequence_repeats([], pattern)
        assert count == 0

    def test_count_sequence_repeats_single_occurrence(self):
        """测试单次出现的序列重复计数"""
        history = ["designer", "coder", "verifier"]
        pattern = ["designer", "coder"]
        count = WorkflowController.count_sequence_repeats(history, pattern)
        assert count == 1

    def test_count_sequence_repeats_multiple_occurrences(self):
        """测试多次出现的序列重复计数"""
        history = ["designer", "coder", "verifier", "designer", "coder", "verifier"]
        pattern = ["designer", "coder", "verifier"]
        count = WorkflowController.count_sequence_repeats(history, pattern)
        assert count == 2

    def test_count_sequence_repeats_partial_match(self):
        """测试部分匹配的序列重复计数"""
        history = ["designer", "coder", "verifier", "designer", "coder"]
        pattern = ["designer", "coder", "verifier"]
        count = WorkflowController.count_sequence_repeats(history, pattern)
        assert count == 1  # 只有完整的一次匹配

    def test_get_illegal_agent_step_limit_exceeded(self):
        """测试步数限制超标的违法agent获取"""
        illegal_agents = WorkflowController.get_illegal_agent(
            step_count=25,  # 超过限制
            max_step=20,
            current_agent_name="designer",
            agent_history=["designer", "coder"],
            repeat_limits={},
            agent_info={"designer": {}, "coder": {}, "verifier": {}}
        )
        
        # 应该返回所有agent作为违法agent
        assert len(illegal_agents) == 3
        assert "designer" in illegal_agents
        assert "coder" in illegal_agents
        assert "verifier" in illegal_agents

    def test_get_illegal_agent_consecutive_limit_exceeded(self):
        """测试连续重复限制超标的违法agent获取"""
        illegal_agents = WorkflowController.get_illegal_agent(
            step_count=5,
            max_step=20,
            current_agent_name="designer",
            agent_history=["designer", "designer", "designer", "designer"],  # 4次连续
            repeat_limits={
                "single_agent": {
                    "designer": 3  # 限制为3次
                }
            },
            agent_info={"designer": {}, "coder": {}, "verifier": {}}
        )
        
        # designer应该被标记为违法agent
        assert "designer" in illegal_agents

    def test_get_illegal_agent_sequence_limit_exceeded(self):
        """测试序列重复限制超标的违法agent获取"""
        illegal_agents = WorkflowController.get_illegal_agent(
            step_count=10,
            max_step=20,
            current_agent_name="coder",  # 序列的最后一个agent
            agent_history=["designer", "coder", "verifier", "designer", "coder"],  # 两次重复
            repeat_limits={
                "sequences": {
                    "test_sequence": {
                        "pattern": ["designer", "coder"],  # 限制模式
                        "max_repeats": 1  # 限制为1次
                    }
                }
            },
            agent_info={"designer": {}, "coder": {}, "verifier": {}}
        )
        
        # 序列的第一个agent应该被标记为违法agent
        assert "designer" in illegal_agents

    def test_get_valid_next_agent_no_illegal_agents(self):
        """测试没有违法agent时的有效下一步获取"""
        agent_next_mapping = {
            "designer": {"coder"},
            "coder": {"verifier"},
            "verifier": {"designer", "finish"}
        }
        
        valid_agents = WorkflowController.get_valid_next_agent(
            agent_name="designer",
            agent_next_mapping=agent_next_mapping,
            step_count=5,
            max_step=20,
            current_agent_name="designer",
            agent_history=["coder", "designer"],
            repeat_limits={},
            agent_info={"designer": {}, "coder": {}, "verifier": {}}
        )
        
        assert valid_agents == {"coder"}

    def test_get_valid_next_agent_with_illegal_agents(self):
        """测试有违法agent时的有效下一步获取"""
        agent_next_mapping = {
            "verifier": {"designer", "finish"}
        }
        
        valid_agents = WorkflowController.get_valid_next_agent(
            agent_name="verifier",
            agent_next_mapping=agent_next_mapping,
            step_count=25,  # 超过限制
            max_step=20,
            current_agent_name="verifier",
            agent_history=["designer", "coder"],
            repeat_limits={},
            agent_info={"designer": {}, "coder": {}, "verifier": {}}
        )
        
        # 由于所有agent都是违法的，应该返回空集合
        assert valid_agents == set()