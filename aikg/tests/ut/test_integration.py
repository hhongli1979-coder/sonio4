"""Integration tests for AIKG Client-Server components"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from ai_kernel_generator.client.aikg_client import AIKGClient
from ai_kernel_generator.server.task_manager import TaskManager, TaskStatus


@pytest.mark.level0
def test_client_server_integration():
    """Test basic integration between client and server components"""
    # This test verifies that client and server components can work together
    # without actually starting the server, by testing data flow
    
    # Create client
    client = AIKGClient("http://test-server:8000")
    assert client is not None
    
    # Test that client has all required methods
    assert hasattr(client, 'submit_task')
    assert hasattr(client, 'get_task_status')
    assert hasattr(client, 'get_task_result')
    assert hasattr(client, 'wait_for_completion')
    assert hasattr(client, 'health_check')


@pytest.mark.level0
def test_task_data_flow():
    """Test that task data can flow properly between components"""
    # Simulate task creation in server
    task_manager = TaskManager()
    
    task_data = {
        "op_name": "test_op",
        "task_desc": "import torch\\nprint('hello')",
        "dsl": "triton",
        "framework": "torch",
        "backend": "cuda", 
        "arch": "a100",
        "config": {
            "workflow_config_path": "default_workflow.yaml",
            "log_dir": "~/aikg_logs"
        }
    }
    
    # Create task
    task_id = asyncio.run(task_manager.create_task(task_data))
    assert task_id is not None
    
    # Verify task was created properly
    task_info = asyncio.run(task_manager.get_task(task_id))
    assert task_info is not None
    assert task_info.task_data == task_data
    assert task_info.status == TaskStatus.SUBMITTED


@pytest.mark.level0
def test_task_status_flow():
    """Test that task status transitions work correctly"""
    task_manager = TaskManager()
    
    task_data = {
        "op_name": "status_test_op",
        "task_desc": "test",
        "dsl": "triton",
        "framework": "torch",
        "backend": "cuda",
        "arch": "a100"
    }
    
    task_id = asyncio.run(task_manager.create_task(task_data))
    
    # Verify initial status
    status_info = asyncio.run(task_manager.get_task_status(task_id))
    assert status_info["status"] == "submitted"
    
    # Update to running
    asyncio.run(task_manager.update_task_status(task_id, TaskStatus.RUNNING))
    status_info = asyncio.run(task_manager.get_task_status(task_id))
    assert status_info["status"] == "running"
    
    # Update to completed
    result_data = {"success": True, "results": []}
    asyncio.run(task_manager.update_task_status(task_id, TaskStatus.COMPLETED, result=result_data))
    status_info = asyncio.run(task_manager.get_task_status(task_id))
    assert status_info["status"] == "completed"
    assert status_info["result"] == result_data


@pytest.mark.level0
def test_client_server_data_compatibility():
    """Test that client and server handle the same data structures"""
    # This verifies that the data structures used by client and server are compatible
    
    # Define task data that would be sent from client to server
    task_request = {
        "op_name": "compat_test_op",
        "task_desc": "import torch\\nprint('hello')",
        "dsl": "triton",
        "framework": "torch",
        "backend": "cuda",
        "arch": "a100",
        "config": {
            "workflow_config_path": "default_workflow.yaml",
            "log_dir": "~/aikg_logs",
            "agent_model_config": {
                "coder": "default",
                "api_generator": "default"
            },
            "database_config": {
                "enable_rag": False
            }
        },
        "max_rounds": 1,
        "parallel_num": 1,
        "device_list": [0]
    }
    
    # Create a task manager and submit this data (simulating server receiving client request)
    task_manager = TaskManager()
    task_id = asyncio.run(task_manager.create_task(task_request))
    
    # Retrieve the task and verify it's stored correctly
    task_info = asyncio.run(task_manager.get_task(task_id))
    assert task_info is not None
    assert task_info.task_data == task_request
    
    # Verify that all required fields are present
    assert "op_name" in task_info.task_data
    assert "task_desc" in task_info.task_data
    assert "dsl" in task_info.task_data
    assert "framework" in task_info.task_data
    assert "backend" in task_info.task_data
    assert "arch" in task_info.task_data
    
    print(f"✓ Task data compatibility verified - Task ID: {task_id}")


if __name__ == "__main__":
    pytest.main([__file__])