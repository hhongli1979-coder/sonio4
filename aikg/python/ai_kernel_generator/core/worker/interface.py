from abc import ABC, abstractmethod
from typing import Tuple, Any, Dict, Union

class WorkerInterface(ABC):
    """
    Abstract base class for AIKG Workers (Local and Remote).
    """

    @abstractmethod
    async def verify(self, package_data: Union[bytes, str], task_id: str, op_name: str, timeout: int = 300) -> Tuple[bool, str]:
        """
        Execute verification task.

        Args:
            package_data: Verification project内容。可为TAR字节流（远程/本地通用）
                或本地目录路径（仅LocalWorker直接复用现有目录时使用）。
            task_id: Unique task identifier.
            op_name: Operator name.
            timeout: Execution timeout in seconds.

        Returns:
            Tuple[bool, str]: (success, log_output)
        """
        pass

    @abstractmethod
    async def profile(self, package_data: bytes, task_id: str, op_name: str, profile_settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute profiling task.

        Args:
            package_data: The compressed verification project (TAR bytes).
            task_id: Unique task identifier.
            op_name: Operator name.
            profile_settings: Settings for profiling (e.g., warmup_times, run_times).

        Returns:
            Dict[str, Any]: Profiling results (gen_time, base_time, speedup, etc.)
        """
        pass
