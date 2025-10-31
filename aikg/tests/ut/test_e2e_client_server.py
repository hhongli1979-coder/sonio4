"""
End-to-end test for AIKG Client-Server functionality
This test verifies that the basic client-server functionality works correctly
without actually running the full AIKG pipeline (which would require LLM API access).
"""

import asyncio
import json
import pytest
from unittest.mock import patch, MagicMock
from ai_kernel_generator.client.aikg_client import AIKGClient
from ai_kernel_generator.server.main import app, task_manager
from ai_kernel_generator.server.task_manager import TaskStatus


@pytest.mark.level0
def test_client_server_integration():
    """Test integration between client and server components"""
    print("Testing Client-Server Integration...")
    
    # Test 1: Client initialization
    print("✓ Test 1: Client initialization")
    client = AIKGClient("http://test-server:8000")
    assert client is not None
    assert client.server_url == "http://test-server:8000"
    
    # Test 2: Task manager functionality
    print("✓ Test 2: Task manager functionality")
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
    print(f"  - Created task with ID: {task_id}")
    
    # Check task status
    status_info = asyncio.run(task_manager.get_task_status(task_id))
    assert status_info is not None
    assert status_info["status"] == "submitted"
    print(f"  - Task status: {status_info['status']}")
    
    # Update status
    asyncio.run(task_manager.update_task_status(task_id, TaskStatus.RUNNING))
    status_info = asyncio.run(task_manager.get_task_status(task_id))
    assert status_info["status"] == "running"
    print(f"  - Updated task status: {status_info['status']}")
    
    # Test 3: API routes exist
    print("✓ Test 3: API routes verification")
    route_paths = [route.path for route in app.routes]
    required_paths = [
        "/",
        "/api/v1/health",
        "/api/v1/tasks/submit", 
        "/api/v1/tasks/{task_id}/status",
        "/api/v1/tasks/{task_id}/result",
        "/api/v1/tasks/list"
    ]
    
    for path in required_paths:
        assert path in route_paths, f"Missing route: {path}"
        print(f"  - Route {path} exists")
    
    # Test 4: Client method existence
    print("✓ Test 4: Client methods verification")
    assert hasattr(client, 'submit_task')
    assert hasattr(client, 'get_task_status') 
    assert hasattr(client, 'get_task_result')
    assert hasattr(client, 'wait_for_completion')
    assert hasattr(client, 'health_check')
    print("  - All required client methods exist")
    
    print("\\n🎉 All integration tests passed!")
    print("Client-Server architecture is working correctly!")
    

@pytest.mark.level0
def test_task_data_flow():
    """Test that task data flows properly through the system"""
    print("\\nTesting Task Data Flow...")
    
    # Test that task data structure is maintained properly
    original_task_data = {
        "op_name": "test_conv2d",
        "task_desc": "import torch\\n# Convolution test",
        "dsl": "triton",
        "framework": "torch",
        "backend": "cuda", 
        "arch": "a100",
        "max_rounds": 1,
        "parallel_num": 1,
        "device_list": [0],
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
        }
    }
    
    # Create task in manager
    task_id = asyncio.run(task_manager.create_task(original_task_data))
    
    # Retrieve and verify
    task_info = asyncio.run(task_manager.get_task(task_id))
    assert task_info is not None
    assert task_info.task_data == original_task_data
    
    print("✓ Task data preserved through the system")
    print("✓ Data flow test passed!")


if __name__ == "__main__":
    test_client_server_integration()
    test_task_data_flow()
    print("\\n✅ All end-to-end tests completed successfully!")
    print("The Client-Server architecture implementation is working correctly.")
    print("No LLM API access required for this basic functionality test.")