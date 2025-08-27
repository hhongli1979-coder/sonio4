#!/usr/bin/env python3
"""单个任务执行器 - 重构版"""
import os
import sys
import json
import asyncio
import logging
import argparse
from datetime import datetime

# 先将当前目录添加到sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from ai_kernel_generator.config.config_validator import load_config
from ai_kernel_generator.core.async_pool.device_pool import DevicePool
from ai_kernel_generator.core.task import Task
from mock_utils import setup_mock_patches

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TaskRunner:
    """任务执行器"""
    
    def __init__(self, config_file: str):
        self.config_file = config_file
        self.config = None
        self.task = None
        
    def load_config(self):
        """加载任务配置"""
        with open(self.config_file, 'r') as f:
            self.config = json.load(f)
        logger.info(f"加载配置: {self.config['task_name']}")
        
    def setup_environment(self):
        """设置环境变量"""
        os.environ['AIKG_STREAM_OUTPUT'] = 'on'
        
        if self.config['use_mock']:
            os.environ['AIKG_DEEPSEEK_API_KEY'] = 'mock-key'
        else:
            os.environ['AIKG_DEEPSEEK_API_KEY'] = self.config.get('deepseek_api_key', '')
            
    def create_task(self):
        """创建任务对象"""
        # 创建设备池和配置
        aikg_config = load_config(self.config['dsl'])
        
        # 覆盖配置中的log_dir，使用基础日志目录
        # AIKG会自动在此目录下创建算子子目录
        if 'base_log_dir' in self.config:
            aikg_config['log_dir'] = os.path.abspath(self.config['base_log_dir'])
        
        device_pool = DevicePool([0])
        
        # 创建任务
        self.task = Task(
            op_name=self.config['op_name'],
            task_desc=self.config['task_desc'],
            task_id=self.config['task_id'],
            dsl=self.config['dsl'],
            backend=self.config['backend'],
            arch=self.config['arch'],
            config=aikg_config,
            device_pool=device_pool,
            framework=self.config['framework'],
            workflow=self.config['workflow']
        )
        
    async def run_task(self) -> bool:
        """执行任务
        
        Returns:
            bool: 任务是否成功
        """
        print(f"Task: {self.config['task_name']}")
        print(f"Started: {self.config['start_time']}")
        print("=" * 60)
        
        try:
            if self.config['use_mock']:
                # 使用Mock模式
                patches = setup_mock_patches()
                for patch in patches:
                    patch.start()
                
                try:
                    result = await self.task.run()
                finally:
                    for patch in patches:
                        patch.stop()
            else:
                # 真实执行
                result = await self.task.run()
            
            print(f"\n任务执行结果: {result[-1]['verifier_result']}")
            print("=" * 60)
            
            # 判断是否成功
            return bool(result and result[1])
            
        except Exception as e:
            logger.error(f"任务执行失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    async def execute(self) -> bool:
        """执行完整流程
        
        Returns:
            bool: 是否成功
        """
        # 加载配置
        self.load_config()
        
        # 设置环境
        self.setup_environment()
        
        # 创建任务
        self.create_task()
        
        # 执行任务
        return await self.run_task()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Air任务执行器')
    parser.add_argument('--config', type=str, required=True, 
                       help='任务配置JSON文件')
    parser.add_argument('--log-file', type=str, 
                       help='日志输出文件')
    args = parser.parse_args()
    
    # 如果指定了日志文件，重定向输出和配置logging
    if args.log_file:
        log_file = open(args.log_file, 'w', buffering=1)
        sys.stdout = log_file
        sys.stderr = log_file
        
        # 配置logging输出到文件
        # 获取根日志记录器
        root_logger = logging.getLogger()
        # 移除现有的handler
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        # 添加文件handler
        file_handler = logging.StreamHandler(log_file)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        root_logger.addHandler(file_handler)
        root_logger.setLevel(logging.DEBUG)
    
    # 创建任务执行器
    runner = TaskRunner(args.config)
    
    try:
        # 执行任务
        success = asyncio.run(runner.execute())
        
        # 如果有日志文件，关闭它
        if args.log_file:
            log_file.close()
        
        # 根据结果返回退出码
        sys.exit(0 if success else 1)
        
    except Exception as e:
        logger.error(f"执行失败: {e}")
        import traceback
        traceback.print_exc()
        
        if args.log_file:
            log_file.close()
        
        sys.exit(1)


if __name__ == "__main__":
    main()