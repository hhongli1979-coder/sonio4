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
import tempfile
import os
from pathlib import Path
from ai_kernel_generator.utils.collector import Collector, get_collector


class TestCollector:
    """测试Collector类"""

    @pytest.mark.asyncio
    async def test_collector_singleton(self):
        """测试Collector单例模式"""
        collector1 = await get_collector()
        collector2 = await get_collector()
        assert collector1 is collector2

    @pytest.mark.asyncio
    async def test_collector_set_config_default(self):
        """测试Collector设置默认配置"""
        collector = await get_collector()
        collector.set_config(None)
        
        # 应该使用默认目录
        assert collector._save_dir is not None
        assert collector._save_dir == Path.cwd() / "save_data"

    @pytest.mark.asyncio
    async def test_collector_set_config_custom(self):
        """测试Collector设置自定义配置"""
        collector = await get_collector()
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_dir = Path(tmp_dir) / "test.log"
            config = {"log_dir": str(log_dir)}
            collector.set_config(config)
            
            # 应该使用配置中的目录
            expected_dir = log_dir.parent / "save_data"
            assert collector._save_dir == expected_dir

    @pytest.mark.asyncio
    async def test_collector_collect_success(self):
        """测试Collector成功收集数据"""
        collector = await get_collector()
        initial_count = collector._counter
        
        test_data = {
            "agent_name": "test_agent",
            "hash": "test_hash",
            "data": "test_data"
        }
        
        await collector.collect(test_data)
        
        # 计数器应该增加
        assert collector._counter == initial_count + 1
        
        # 数据应该被存储
        key = ("test_agent", "test_hash")
        assert key in collector._store

    @pytest.mark.asyncio
    async def test_collector_collect_overwrite(self):
        """测试Collector覆盖已存在的数据"""
        collector = await get_collector()
        
        # 首次收集
        test_data1 = {
            "agent_name": "test_agent",
            "hash": "test_hash",
            "data": "test_data1"
        }
        await collector.collect(test_data1)
        
        # 覆盖收集
        test_data2 = {
            "agent_name": "test_agent",
            "hash": "test_hash",
            "data": "test_data2"
        }
        await collector.collect(test_data2)
        
        # 应该覆盖原有数据
        key = ("test_agent", "test_hash")
        assert collector._store[key]["data"]["data"] == "test_data2"

    @pytest.mark.asyncio
    async def test_collector_generate_filename(self):
        """测试Collector生成文件名"""
        collector = await get_collector()
        
        filename = collector._generate_filename("test/agent", "test\\hash", {"test": "data"})
        
        # 文件名应该不包含非法字符
        assert "/" not in filename
        assert "\\" not in filename
        assert filename.endswith(".json")

    @pytest.mark.asyncio
    async def test_collector_save_json_file_success(self):
        """测试Collector成功保存JSON文件"""
        collector = await get_collector()
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            collector._save_dir = Path(tmp_dir)
            
            test_data = {"test": "data"}
            filename = "test.json"
            success = collector._save_json_file(test_data, filename)
            
            assert success is True
            
            # 文件应该被创建
            file_path = collector._save_dir / filename
            assert file_path.exists()
            
            # 文件内容应该正确
            with open(file_path, 'r', encoding='utf-8') as f:
                saved_data = json.load(f)
                assert saved_data == test_data

    @pytest.mark.asyncio
    async def test_collector_save_json_file_no_save_dir(self):
        """测试Collector保存JSON文件时没有保存目录"""
        collector = await get_collector()
        collector._save_dir = None
        
        test_data = {"test": "data"}
        filename = "test.json"
        success = collector._save_json_file(test_data, filename)
        
        assert success is False

    @pytest.mark.asyncio
    async def test_collector_prepare_and_remove_data_with_task_id(self):
        """测试Collector准备和移除带任务ID的数据"""
        collector = await get_collector()
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            collector.set_config({"log_dir": str(Path(tmp_dir) / "test.log")})
            
            # 收集测试数据
            await collector.collect({
                "agent_name": "test_agent1",
                "hash": "test_hash1",
                "task_id": "test_task"
            })
            
            await collector.collect({
                "agent_name": "test_agent2",
                "hash": "test_hash2"
                # 无task_id
            })
            
            # 准备数据
            files = await collector.prepare_and_remove_data(task_id="test_task")
            
            # 应该准备两个文件（指定任务的数据 + 无task_id的数据）
            assert len(files) >= 1

    @pytest.mark.asyncio
    async def test_collector_prepare_database_data(self):
        """测试Collector准备数据库数据"""
        collector = await get_collector()
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            collector.set_config({"log_dir": str(Path(tmp_dir) / "test.log")})
            
            task_info = {
                "backend": "cuda",
                "arch_name": "a100",
                "framework": "torch",
                "dsl": "triton",
                "task_desc": "test_desc",
                "coder_code": "test_code",
                "profile_res": (1.0, 2.0, 2.0)
            }
            
            db_file = collector.prepare_database_data(task_info)
            
            # 应该返回文件路径
            assert db_file != ""
            assert db_file.endswith(".json")

    @pytest.mark.asyncio
    async def test_collector_validate_data_fields_complete(self):
        """测试Collector验证完整数据字段"""
        collector = await get_collector()
        
        complete_data = {
            'hash': 'test_hash',
            'agent_name': 'designer',
            'op_name': 'test_op',
            'dsl': 'triton',
            'backend': 'cuda',
            'arch': 'A100',
            'framework': 'torch',
            'task_desc': 'test task',
            'model_name': 'deepseek_r1_default',
            'content': 'generated code',
            'formatted_prompt': 'test prompt',
            'reasoning_content': 'reasoning',
            'response_metadata': 'metadata'
        }
        
        # 应该不抛出异常
        collector._validate_data_fields(complete_data)

    @pytest.mark.asyncio
    async def test_collector_validate_data_fields_incomplete(self):
        """测试Collector验证不完整数据字段"""
        collector = await get_collector()
        
        incomplete_data = {
            'hash': 'test_hash',
            'agent_name': 'coder',
            'op_name': 'test_op'
            # 缺少多个必需字段
        }
        
        # 应该不抛出异常，但会记录警告
        collector._validate_data_fields(incomplete_data)

    @pytest.mark.asyncio
    async def test_collector_is_empty_value(self):
        """测试Collector空值检测"""
        collector = await get_collector()
        
        # 测试各种空值
        assert collector._is_empty_value(None) is True
        assert collector._is_empty_value("") is True
        assert collector._is_empty_value("   ") is True
        assert collector._is_empty_value([]) is True
        assert collector._is_empty_value({}) is True
        
        # 测试非空值
        assert collector._is_empty_value("test") is False
        assert collector._is_empty_value(0) is False
        assert collector._is_empty_value(False) is False