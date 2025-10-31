"""AIKG Client SDK for interacting with AIKG Server"""

import requests
import time
import logging
from typing import Dict, Any, Optional
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class AIKGClient:
    """Client for AIKG Server API"""
    
    def __init__(self, server_url: str):
        """
        Initialize the AIKG client
        
        Args:
            server_url: URL of the AIKG server (e.g., "http://localhost:8777")
        """
        self.server_url = server_url.rstrip('/')
        self.session = requests.Session()
    
    def submit_task(
        self,
        op_name: str,
        task_desc: str,
        dsl: str,
        framework: str,
        backend: str,
        arch: str,
        device_id: int = 0,
        workflow: str = "default_workflow",
        process_type: str = "normal"
    ) -> str:
        """
        Submit a new AIKG task to the server
        
        Args:
            op_name: Name of the operator to generate
            task_desc: Task description in benchmark format
            dsl: Target DSL (e.g., "triton", "swft")
            framework: Source framework (e.g., "torch", "mindspore")
            backend: Target backend (e.g., "ascend", "cuda")
            arch: Target architecture (e.g., "ascend910b4", "a100")
            device_id: Device ID to use (default: 0)
            workflow: Workflow to use (default: "default_workflow", only for normal process)
            process_type: Process type - "normal" for regular workflow, "evolve" for evolution process (default: "normal")
            
        Returns:
            Task ID for the submitted task
        """
        url = f"{self.server_url}/api/v1/tasks/submit"
        
        # Prepare request data
        request_data = {
            "op_name": op_name,
            "task_desc": task_desc,
            "dsl": dsl,
            "framework": framework,
            "backend": backend,
            "arch": arch,
            "device_id": device_id,
            "workflow": workflow,
            "process_type": process_type
        }
        
        try:
            response = self.session.post(url, json=request_data)
            response.raise_for_status()
            
            result = response.json()
            task_id = result.get("task_id")
            
            if not task_id:
                raise Exception(f"Server response missing task_id: {result}")
                
            logger.info(f"Task submitted successfully. Task ID: {task_id}")
            return task_id
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error submitting task: {e}")
            if e.response is not None:
                logger.error(f"Server response: {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error submitting task: {e}")
            raise
    
    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """
        Get the status of a task
        
        Args:
            task_id: ID of the task to check
            
        Returns:
            Task status information
        """
        url = f"{self.server_url}/api/v1/tasks/{task_id}/status"
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error getting task status: {e}")
            if e.response is not None:
                logger.error(f"Server response: {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error getting task status: {e}")
            raise
    
    def get_task_result(self, task_id: str) -> Dict[str, Any]:
        """
        Get the result of a completed task
        
        Args:
            task_id: ID of the task to get result for
            
        Returns:
            Task result if completed
        """
        url = f"{self.server_url}/api/v1/tasks/{task_id}/result"
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error getting task result: {e}")
            if e.response is not None:
                logger.error(f"Server response: {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error getting task result: {e}")
            raise
    
    def wait_for_completion(self, task_id: str, timeout: int = 3600, poll_interval: int = 10) -> Dict[str, Any]:
        """
        Wait for a task to complete and return the result
        
        Args:
            task_id: ID of the task to wait for
            timeout: Maximum time to wait in seconds (default: 1 hour)
            poll_interval: Time interval between status checks in seconds (default: 10s)
            
        Returns:
            Task result when completed
        """
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            status_info = self.get_task_status(task_id)
            status = status_info.get("status", "unknown")
            
            logger.info(f"Task {task_id} status: {status}")
            
            if status == "completed":
                return self.get_task_result(task_id)
            elif status == "failed":
                error_msg = status_info.get("error", "Unknown error")
                raise Exception(f"Task {task_id} failed: {error_msg}")
            
            # Wait before next check
            time.sleep(poll_interval)
        
        raise TimeoutError(f"Task {task_id} did not complete within {timeout} seconds")
    
    def health_check(self) -> Dict[str, Any]:
        """Check if the server is healthy"""
        try:
            url = f"{self.server_url}/api/v1/health"
            response = self.session.get(url)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Health check failed: {e}")
            return {"status": "unhealthy", "error": str(e)}