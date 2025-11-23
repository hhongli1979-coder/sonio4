from dataclasses import dataclass, field
from typing import List, Optional, Set
import asyncio
import logging
from .interface import WorkerInterface

logger = logging.getLogger(__name__)

@dataclass
class WorkerInfo:
    worker: WorkerInterface
    backend: str
    arch: str
    tags: Set[str] = field(default_factory=set)
    capacity: int = 1
    load: int = 0

class WorkerManager:
    """
    Worker 管理器，负责 Worker 的注册、发现和负载均衡。
    注意：此管理器不负责资源的互斥锁定，只负责基于负载计数的路由选择。
    实际的资源互斥由 Worker 内部的 DevicePool 负责。
    """
    def __init__(self):
        self._workers: List[WorkerInfo] = []
        self._lock = asyncio.Lock()

    async def register(self, worker: WorkerInterface, backend: str, arch: str, tags: Set[str] = None, capacity: int = 1):
        """
        注册一个 Worker。
        
        Args:
            worker: Worker 实例
            backend: 后端类型 (cuda/ascend/cpu)
            arch: 硬件架构
            tags: 标签集合 (例如 {"local", "fast"})
            capacity: 并发能力 (通常对应设备卡数)
        """
        async with self._lock:
            info = WorkerInfo(
                worker=worker,
                backend=backend,
                arch=arch,
                tags=tags or set(),
                capacity=max(1, capacity)
            )
            self._workers.append(info)
            logger.info(f"Registered worker: backend={backend}, arch={arch}, capacity={capacity}")

    async def select(self, backend: str, arch: Optional[str] = None, tags: Set[str] = None) -> Optional[WorkerInterface]:
        """
        选择最佳 Worker。
        策略：
        1. 筛选符合 backend, arch, tags 的 Worker
        2. 在候选者中选择负载率 (load/capacity) 最低的
        3. 增加该 Worker 的 load 计数 (不独占，仅计数)
        
        Returns:
            WorkerInterface or None
        """
        async with self._lock:
            candidates = []
            for info in self._workers:
                if info.backend != backend:
                    continue
                if arch and info.arch != arch:
                    continue
                if tags and not tags.issubset(info.tags):
                    continue
                candidates.append(info)
            
            if not candidates:
                return None

            # 负载均衡策略：选择负载率最低的
            best_info = min(candidates, key=lambda w: w.load / w.capacity)
            
            best_info.load += 1
            logger.debug(f"Selected worker {id(best_info.worker)} (load={best_info.load}/{best_info.capacity})")
            return best_info.worker

    async def release(self, worker: WorkerInterface):
        """
        归还 Worker (减少负载计数)。
        应在任务完成或异常退出时调用。
        """
        async with self._lock:
            for info in self._workers:
                if info.worker is worker:
                    info.load = max(0, info.load - 1)
                    logger.debug(f"Released worker {id(info.worker)} (load={info.load}/{info.capacity})")
                    return
            logger.warning("Released unknown worker")

    async def get_status(self) -> List[dict]:
        """获取所有 Worker 的状态快照"""
        async with self._lock:
            return [
                {
                    "backend": w.backend,
                    "arch": w.arch,
                    "load": w.load,
                    "capacity": w.capacity,
                    "tags": list(w.tags)
                }
                for w in self._workers
            ]

# 全局单例
_GLOBAL_MANAGER = WorkerManager()

def get_worker_manager() -> WorkerManager:
    return _GLOBAL_MANAGER

