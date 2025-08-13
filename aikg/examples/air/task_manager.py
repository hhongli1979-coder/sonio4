"""任务管理模块"""
import os
import sys
import json
import asyncio
import logging
from datetime import datetime
from typing import List, Dict, Tuple

from ai_kernel_generator import get_project_root
# 添加项目路径
sys.path.insert(0, f'{get_project_root()}/../../tests')

# 从tests目录导入需要的函数
from utils import get_kernelbench_task_desc, add_op_prefix

# 然后将当前目录插入到最前面，以便后续导入
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# 导入本地配置
from config import (
    DSL, BACKEND, ARCH, FRAMEWORK, USE_MOCK, 
    DEEPSEEK_API_KEY, MAX_CONCURRENT_TASKS
)

logger = logging.getLogger(__name__)


def get_numpy_benchmark_names(task_index_list):
    """获取numpy框架的benchmark名称列表
    
    Args:
        task_index_list: 任务索引列表
        
    Returns:
        list: benchmark名称列表
    """
    if not task_index_list:
        return None
        
    aikg_path = f'{get_project_root()}/../..'
    task_path = os.path.join(aikg_path, 'benchmark', 'kernelbench', 'numpy')
    
    if not os.path.exists(task_path):
        logger.error(f"Numpy benchmark目录不存在: {task_path}")
        return None
    
    matched_dirs = []
    for task_index in task_index_list:
        # 查找以索引开头的目录
        pattern = f"{task_index}_"
        for dir_name in os.listdir(task_path):
            dir_path = os.path.join(task_path, dir_name)
            if os.path.isdir(dir_path) and dir_name.startswith(pattern):
                matched_dirs.append(dir_name)
                break
    
    return matched_dirs if matched_dirs else None


class TaskInfo:
    """任务信息类"""
    def __init__(self, task_id: str, task_name: str, op_name: str, task_desc: str):
        self.task_id = task_id
        self.task_name = task_name
        self.op_name = op_name
        self.task_desc = task_desc
        self.config_file = None
        self.log_file = None
        self.status = 'pending'
        self.result = None


class TaskManager:
    """任务管理器"""
    
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        self.tasks: List[TaskInfo] = []
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)
        
    def create_tasks_from_benchmarks(self, benchmark_indices: List[int]) -> List[TaskInfo]:
        """从benchmark索引创建任务
        
        Args:
            benchmark_indices: benchmark索引列表
            
        Returns:
            List[TaskInfo]: 创建的任务列表
        """
        # 对于numpy框架使用自定义函数
        if FRAMEWORK == 'numpy':
            benchmark_names = get_numpy_benchmark_names(benchmark_indices)
        else:
            # 对于其他框架使用原有函数（需要导入）
            from utils import get_kernelbench_op_name
            benchmark_names = get_kernelbench_op_name(benchmark_indices, framework=FRAMEWORK)
            
        if not benchmark_names:
            logger.error("无法获取benchmark数据")
            return []
        
        logger.info(f"获取到 {len(benchmark_names)} 个benchmark: {benchmark_names}")
        
        for i, benchmark_name in enumerate(benchmark_names):
            try:
                task_desc = get_kernelbench_task_desc(benchmark_name, framework=FRAMEWORK)
                op_name = add_op_prefix(benchmark_name)
                
                task_info = TaskInfo(
                    task_id=f"task_{i:02d}",
                    task_name=op_name,
                    op_name=op_name,
                    task_desc=task_desc
                )
                
                self.tasks.append(task_info)
                logger.info(f"✅ 任务创建成功: {op_name}")
                
            except Exception as e:
                logger.error(f"❌ 创建任务失败 {benchmark_name}: {e}")
        
        return self.tasks
    
    def prepare_task_config(self, task: TaskInfo) -> Dict:
        """准备任务配置
        
        Args:
            task: 任务信息
            
        Returns:
            Dict: 任务配置字典
        """
        config = {
            'task_id': task.task_id,
            'task_name': task.task_name,
            'op_name': task.op_name,
            'task_desc': task.task_desc,
            'dsl': DSL,
            'backend': BACKEND,
            'arch': ARCH,
            'framework': FRAMEWORK,
            'workflow': 'coder_only_workflow',
            'use_mock': USE_MOCK,
            'deepseek_api_key': DEEPSEEK_API_KEY,
            'start_time': datetime.now().isoformat(),
            'base_log_dir': self.log_dir  # 传递基础日志目录
        }
        
        # 设置配置文件和日志文件路径 - 暂时放在基础目录
        task.config_file = os.path.join(self.log_dir, f"{task.task_name}_config.json")
        task.log_file = os.path.join(self.log_dir, f"{task.task_name}_main.log")
        
        # 保存配置文件
        with open(task.config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        # 预生成 prompt 文件
        try:
            from prompt_generator import generate_coder_prompt
            prompt_dir = os.path.join(self.log_dir, "prompts", task.task_name)
            prompt_file = generate_coder_prompt(
                task_name=task.op_name,
                task_desc=task.task_desc,
                dsl=DSL,
                output_dir=prompt_dir
            )
            logger.info(f"预生成 prompt: {prompt_file}")
        except Exception as e:
            logger.warning(f"预生成 prompt 失败: {e}")
        
        return config
    
    async def run_single_task(self, task: TaskInfo) -> Tuple[str, bool]:
        """运行单个任务
        
        Args:
            task: 任务信息
            
        Returns:
            Tuple[str, bool]: (任务名称, 是否成功)
        """
        # 准备任务配置
        self.prepare_task_config(task)
        
        print(f"[{task.task_id}] 开始执行任务: {task.task_name}")
        print(f"[{task.task_id}] 日志文件: {task.log_file}")
        
        # 构建命令
        cmd = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), 'task_runner.py'),
            '--config', task.config_file,
            '--log-file', task.log_file
        ]
        
        # 启动子进程
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL
        )
        
        # 更新状态
        task.status = 'running'
        
        # 等待完成
        returncode = await proc.wait()
        success = (returncode == 0)
        
        # 更新任务状态
        task.status = 'completed' if success else 'failed'
        task.result = success
        
        # 清理配置文件
        try:
            os.remove(task.config_file)
        except:
            pass
        
        if success:
            print(f"[{task.task_id}] 任务完成: ✅ 成功")
        else:
            print(f"[{task.task_id}] 任务完成: ❌ 失败")
            if task.log_file:
                print(f"[{task.task_id}] 📄 查看失败详情: {task.log_file}")
        
        return task.task_name, success
    
    async def run_single_task_with_limit(self, task: TaskInfo) -> Tuple[str, bool]:
        """带并发限制的任务执行
        
        Args:
            task: 任务信息
            
        Returns:
            Tuple[str, bool]: (任务名称, 是否成功)
        """
        async with self.semaphore:
            return await self.run_single_task(task)
    
    async def run_all_tasks(self) -> List[Tuple[str, bool]]:
        """并行运行所有任务
        
        Returns:
            List[Tuple[str, bool]]: 任务结果列表
        """
        if not self.tasks:
            logger.warning("没有任务需要执行")
            return []
        
        print(f"\n开始并行执行 {len(self.tasks)} 个任务 ...")
        
        # 并行执行所有任务
        task_futures = [
            self.run_single_task_with_limit(task) 
            for task in self.tasks
        ]
        
        results = await asyncio.gather(*task_futures, return_exceptions=True)
        
        # 处理异常
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"任务异常: {result}")
                processed_results.append((self.tasks[i].task_name, False))
            else:
                processed_results.append(result)
        
        return processed_results
    
    def get_task_by_name(self, task_name: str) -> TaskInfo:
        """根据任务名称获取任务信息
        
        Args:
            task_name: 任务名称
            
        Returns:
            TaskInfo: 任务信息，如果未找到返回None
        """
        for task in self.tasks:
            if task.task_name == task_name:
                return task
        return None
    
    def get_tasks_summary(self) -> Dict:
        """获取任务执行摘要
        
        Returns:
            Dict: 包含任务统计信息的字典
        """
        total = len(self.tasks)
        completed = sum(1 for t in self.tasks if t.status == 'completed')
        failed = sum(1 for t in self.tasks if t.status == 'failed')
        pending = sum(1 for t in self.tasks if t.status == 'pending')
        running = sum(1 for t in self.tasks if t.status == 'running')
        
        return {
            'total': total,
            'completed': completed,
            'failed': failed,
            'pending': pending,
            'running': running,
            'success_rate': completed / total if total > 0 else 0
        }