"""Unit tests for AIKG Client components"""

import pytest
import requests
from unittest.mock import Mock, patch, MagicMock
from ai_kernel_generator.client.aikg_client import AIKGClient


class TestAIKGClient:
    """Test AIKG Client functionality"""
    
    def setup_method(self):
        """Setup test client"""
        self.client = AIKGClient("http://test-server:8000")
        
    @pytest.mark.level0
    def test_client_initialization(self):
        """Test client initialization"""
        assert self.client.server_url == "http://test-server:8000"
        assert self.client.session is not None
        
        # Test with trailing slash
        client2 = AIKGClient("http://test-server:8000/")
        assert client2.server_url == "http://test-server:8000"
    
    @pytest.mark.level0
    @patch('requests.Session.post')
    def test_submit_task(self, mock_post):
        """Test task submission"""
        # Mock successful response
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "task_id": "test-task-id",
            "status": "submitted",
            "message": "Task submitted successfully"
        }
        mock_post.return_value = mock_response
        
        task_id = self.client.submit_task(
            op_name="test_op",
            task_desc="import torch\\nprint('hello')",
            dsl="triton",
            framework="torch", 
            backend="cuda",
            arch="a100"
        )
        
        assert task_id == "test-task-id"
        mock_post.assert_called_once()
        
        # Check that the call was made with correct parameters
        args, kwargs = mock_post.call_args
        assert args[0] == "http://test-server:8000/api/v1/tasks/submit"
        assert kwargs['json']['op_name'] == "test_op"
        assert kwargs['json']['dsl'] == "triton"
    
    @pytest.mark.level0
    @patch('requests.Session.get')
    def test_get_task_status(self, mock_get):
        """Test getting task status"""
        expected_status = {
            "task_id": "test-task-id",
            "status": "running",
            "created_at": "2023-01-01T00:00:00",
            "updated_at": "2023-01-01T00:01:00"
        }
        
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = expected_status
        mock_get.return_value = mock_response
        
        status_info = self.client.get_task_status("test-task-id")
        
        assert status_info == expected_status
        mock_get.assert_called_once_with("http://test-server:8000/api/v1/tasks/test-task-id/status")
    
    @pytest.mark.level0
    @patch('requests.Session.get')
    def test_get_task_result(self, mock_get):
        """Test getting task result"""
        expected_result = {
            "success": True,
            "data": "test result"
        }
        
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = expected_result
        mock_get.return_value = mock_response
        
        result = self.client.get_task_result("test-task-id")
        
        assert result == expected_result
        mock_get.assert_called_once_with("http://test-server:8000/api/v1/tasks/test-task-id/result")
    
    @pytest.mark.level0
    @patch('ai_kernel_generator.client.aikg_client.AIKGClient.get_task_status')
    @patch('ai_kernel_generator.client.aikg_client.AIKGClient.get_task_result')
    def test_wait_for_completion_success(self, mock_get_result, mock_get_status):
        """Test waiting for task completion (success case)"""
        # Mock status progression: submitted -> running -> completed
        statuses = [
            {"status": "submitted"},
            {"status": "running"},
            {"status": "completed"}
        ]
        
        def status_side_effect(task_id):
            return statuses.pop(0)
        
        mock_get_status.side_effect = status_side_effect
        
        expected_result = {"success": True, "data": "final result"}
        mock_get_result.return_value = expected_result
        
        # Mock time.sleep to avoid actual sleep
        with patch('time.sleep'):
            result = self.client.wait_for_completion("test-task-id", timeout=10, poll_interval=1)
        
        assert result == expected_result
    
    @pytest.mark.level0
    @patch('ai_kernel_generator.client.aikg_client.AIKGClient.get_task_status')
    def test_wait_for_completion_failure(self, mock_get_status):
        """Test waiting for task completion (failure case)"""
        status_info = {"status": "failed", "error": "Test error"}
        mock_get_status.return_value = status_info
        
        with patch('time.sleep'):
            with pytest.raises(Exception) as exc_info:
                self.client.wait_for_completion("test-task-id", timeout=10, poll_interval=1)
        
        assert "Test error" in str(exc_info.value)
    
    @pytest.mark.level0
    @patch('requests.Session.get')
    def test_health_check(self, mock_get):
        """Test health check functionality"""
        expected_health = {"status": "healthy", "message": "AIKG Server is running"}
        
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = expected_health
        mock_get.return_value = mock_response
        
        health = self.client.health_check()
        
        assert health == expected_health
        mock_get.assert_called_once_with("http://test-server:8000/api/v1/health")
    
    @pytest.mark.level0
    @patch('requests.Session.get')
    def test_health_check_failure(self, mock_get):
        """Test health check failure"""
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = requests.RequestException("Connection error")
        mock_get.return_value = mock_response
        
        health = self.client.health_check()
        
        assert health["status"] == "unhealthy"
        assert "Connection error" in health["error"]


if __name__ == "__main__":
    pytest.main([__file__])