"""Task manager for handling AIKG tasks in server mode"""

import asyncio
import uuid
import logging
from typing import Dict, Any, Optional
from enum import Enum
from datetime import datetime

logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    SUBMITTED = "submitted"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TaskInfo:
    """Class to hold task information"""
    def __init__(self, task_id: str, task_data: Dict[str, Any]):
        self.task_id = task_id
        self.task_data = task_data
        self.status = TaskStatus.SUBMITTED
        self.created_at = datetime.now()
        self.updated_at = datetime.now()
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None

    def update_status(self, status: TaskStatus, result: Optional[Dict[str, Any]] = None, error: Optional[str] = None):
        self.status = status
        self.updated_at = datetime.now()
        self.result = result
        self.error = error


class TaskManager:
    """Manages AIKG tasks in server"""
    def __init__(self):
        self.tasks: Dict[str, TaskInfo] = {}
        self._lock = asyncio.Lock()

    async def create_task(self, task_data: Dict[str, Any]) -> str:
        """Create a new task and return task ID"""
        task_id = str(uuid.uuid4())
        task_info = TaskInfo(task_id, task_data)
        
        async with self._lock:
            self.tasks[task_id] = task_info
            
        logger.info(f"Created new task: {task_id}")
        return task_id

    async def get_task(self, task_id: str) -> Optional[TaskInfo]:
        """Get task by ID"""
        async with self._lock:
            return self.tasks.get(task_id)

    async def update_task_status(self, task_id: str, status: TaskStatus, 
                                result: Optional[Dict[str, Any]] = None, 
                                error: Optional[str] = None):
        """Update task status"""
        async with self._lock:
            if task_id in self.tasks:
                self.tasks[task_id].update_status(status, result, error)
                logger.info(f"Updated task {task_id} status to {status.value}")
            else:
                logger.warning(f"Attempted to update non-existent task: {task_id}")

    async def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Get task status information"""
        task_info = await self.get_task(task_id)
        if task_info:
            return {
                "task_id": task_info.task_id,
                "status": task_info.status.value,
                "created_at": task_info.created_at.isoformat(),
                "updated_at": task_info.updated_at.isoformat(),
                "result": task_info.result,
                "error": task_info.error
            }
        return None