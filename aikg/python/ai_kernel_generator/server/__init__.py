"""AIKG Server module for client-server architecture"""

from ai_kernel_generator.server.main import app
from ai_kernel_generator.server.task_manager import TaskManager, TaskStatus

__all__ = ['app', 'TaskManager', 'TaskStatus']