import pytest
import asyncio
from unittest.mock import MagicMock, patch, AsyncMock
from fastapi.testclient import TestClient

from ai_kernel_generator.server.app import app
from ai_kernel_generator.server.job_manager import ServerJobManager
from ai_kernel_generator.client.aikg_client import AIKGClient
from ai_kernel_generator.core.worker.manager import get_worker_manager

# --- JobManager Test ---
@pytest.mark.asyncio
async def test_job_manager_lifecycle():
    """测试 JobManager 的任务提交和状态更新"""
    manager = ServerJobManager()
    request_data = {
        "op_name": "relu",
        "task_desc": "...",
        "job_type": "single",
        "backend": "cuda",
        "workflow": "coder_only_workflow"
    }
    
    # Mock Task.run
    with patch("ai_kernel_generator.server.job_manager.Task") as MockTask:
        mock_instance = MockTask.return_value
        mock_instance.run = AsyncMock(return_value=("relu", True, {}))
        
        job_id = await manager.submit_job(request_data)
        assert job_id is not None
        
        await asyncio.sleep(0.1)
        
        status = manager.get_job_status(job_id)
        assert status["status"] == "completed"
        assert status["result"] is True

# --- Server API Test ---
def test_server_api_submit():
    """测试 Server API 的作业提交接口"""
    client = TestClient(app)
    
    # Mock JobManager submit_job
    with patch("ai_kernel_generator.server.app.get_job_manager") as mock_get_jm:
        mock_jm = mock_get_jm.return_value
        mock_jm.submit_job = AsyncMock(return_value="test-job-id")
        
        resp = client.post("/api/v1/jobs/submit", json={
            "op_name": "relu",
            "task_desc": "...",
            "backend": "cuda"
        })
        assert resp.status_code == 200
        assert resp.json()["job_id"] == "test-job-id"

# --- Client SDK Test ---
def test_client_sdk():
    """测试 Client SDK 的封装逻辑"""
    with patch("requests.post") as mock_post, patch("requests.get") as mock_get:
        client = AIKGClient("http://server:8000")
        
        # Test submit
        mock_post.return_value.json.return_value = {"job_id": "123"}
        mock_post.return_value.status_code = 200
        
        tid = client.submit_job("relu", "desc")
        assert tid == "123"
        mock_post.assert_called_with("http://server:8000/api/v1/jobs/submit", json={
            "op_name": "relu", 
            "task_desc": "desc",
            "job_type": "single",
            "backend": "cuda",
            "arch": "a100",
            "dsl": "triton",
            "framework": "torch"
        })
        
        # Test status
        mock_get.return_value.json.return_value = {"status": "completed"}
        mock_get.return_value.status_code = 200
        
        status = client.get_job_status("123")
        assert status["status"] == "completed"
