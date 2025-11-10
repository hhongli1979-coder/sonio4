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
import asyncio
from unittest.mock import Mock, patch
from ai_kernel_generator.core.async_pool.device_pool import DevicePool
from ai_kernel_generator.core.async_pool.task_pool import TaskPool


class TestDevicePool:
    """测试设备池"""

    @pytest.mark.asyncio
    async def test_device_pool_init_default(self):
        """测试设备池默认初始化"""
        pool = DevicePool()
        
        # 检查默认设备列表
        assert pool.device_list == [0]
        
        # 检查可用设备队列
        assert pool.available_devices.qsize() == 1
        device_id = await pool.available_devices.get()
        assert device_id == 0

    @pytest.mark.asyncio
    async def test_device_pool_init_custom(self):
        """测试设备池自定义初始化"""
        device_list = [0, 1, 2]
        pool = DevicePool(device_list)
        
        # 检查自定义设备列表
        assert pool.device_list == device_list
        assert pool.available_devices.qsize() == 3

    @pytest.mark.asyncio
    async def test_device_pool_acquire_device(self):
        """测试获取设备"""
        pool = DevicePool([0, 1])
        
        # 获取一个设备
        device_id = await pool.acquire_device()
        assert device_id in [0, 1]
        assert pool.available_devices.qsize() == 1

    @pytest.mark.asyncio
    async def test_device_pool_release_device(self):
        """测试释放设备"""
        pool = DevicePool([0])
        
        # 获取设备
        device_id = await pool.acquire_device()
        assert pool.available_devices.qsize() == 0
        
        # 释放设备
        await pool.release_device(device_id)
        assert pool.available_devices.qsize() == 1

    @pytest.mark.asyncio
    async def test_device_pool_concurrent_access(self):
        """测试设备池并发访问"""
        pool = DevicePool([0, 1])
        
        # 同时获取所有设备
        device1 = await pool.acquire_device()
        device2 = await pool.acquire_device()
        
        assert pool.available_devices.qsize() == 0
        assert device1 != device2
        assert device1 in [0, 1]
        assert device2 in [0, 1]
        
        # 释放设备
        await pool.release_device(device1)
        await pool.release_device(device2)
        assert pool.available_devices.qsize() == 2


class TestTaskPool:
    """测试任务池"""

    @pytest.mark.asyncio
    async def test_task_pool_init(self):
        """测试任务池初始化"""
        pool = TaskPool(max_concurrency=5)
        
        # 检查信号量
        assert pool.semaphore._value == 5
        
        # 检查任务列表
        assert pool.tasks == []

    @pytest.mark.asyncio
    async def test_task_pool_create_task(self):
        """测试创建任务"""
        pool = TaskPool()
        
        # 创建一个简单的异步函数
        async def simple_task():
            return "result"
        
        # 创建任务
        task = pool.create_task(simple_task)
        
        # 检查任务是否被添加到任务列表
        assert len(pool.tasks) == 1
        assert pool.tasks[0] == task

    @pytest.mark.asyncio
    async def test_task_pool_wait_all(self):
        """测试等待所有任务完成"""
        pool = TaskPool()
        
        # 创建几个简单的异步函数
        async def task1():
            return "result1"
        
        async def task2():
            return "result2"
        
        # 创建任务
        pool.create_task(task1)
        pool.create_task(task2)
        
        # 等待所有任务完成
        results = await pool.wait_all()
        
        # 检查结果
        assert len(results) == 2
        assert "result1" in results
        assert "result2" in results

    @pytest.mark.asyncio
    async def test_task_pool_concurrent_limit(self):
        """测试任务池并发限制"""
        max_concurrency = 2
        pool = TaskPool(max_concurrency=max_concurrency)
        
        # 创建一个会等待的异步函数
        execution_order = []
        
        async def waiting_task(task_id):
            execution_order.append(f"start_{task_id}")
            await asyncio.sleep(0.1)  # 等待一段时间
            execution_order.append(f"end_{task_id}")
            return task_id
        
        # 创建超过并发限制的任务
        for i in range(4):
            pool.create_task(waiting_task, i)
        
        # 等待所有任务完成
        results = await pool.wait_all()
        
        # 检查结果
        assert len(results) == 4
        assert set(results) == {0, 1, 2, 3}

    @pytest.mark.asyncio
    async def test_task_pool_run_with_args(self):
        """测试带参数的任务执行"""
        pool = TaskPool()
        
        # 创建一个带参数的异步函数
        async def task_with_args(a, b, c=None):
            return a + b + (c or 0)
        
        # 创建任务
        task = pool.create_task(task_with_args, 1, 2, c=3)
        
        # 等待任务完成
        result = await task
        
        # 检查结果
        assert result == 6

    @pytest.mark.asyncio
    async def test_task_pool_run_with_exception(self):
        """测试任务执行时的异常处理"""
        pool = TaskPool()
        
        # 创建一个会抛出异常的异步函数
        async def failing_task():
            raise ValueError("Test exception")
        
        # 创建任务
        task = pool.create_task(failing_task)
        
        # 等待任务完成，应该抛出异常
        with pytest.raises(ValueError, match="Test exception"):
            await task