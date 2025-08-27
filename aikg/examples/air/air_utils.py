"""工具函数模块"""
import os
import logging
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


def create_log_directory(prefix: str = "task_logs") -> str:
    """创建日志目录
    
    Args:
        prefix: 目录前缀
        
    Returns:
        str: 创建的目录路径
    """
    log_dir = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def create_operator_log_directory(base_log_dir: str, operator_name: str) -> str:
    """为特定算子创建日志子目录
    
    Args:
        base_log_dir: 基础日志目录
        operator_name: 算子名称
        
    Returns:
        str: 算子日志目录路径
    """
    operator_log_dir = os.path.join(base_log_dir, operator_name)
    os.makedirs(operator_log_dir, exist_ok=True)
    return operator_log_dir


def setup_logging(level=logging.INFO, log_file: Optional[str] = None):
    """设置日志配置
    
    Args:
        level: 日志级别
        log_file: 日志文件路径（可选）
    """
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def print_banner(title: str, width: int = 80):
    """打印横幅
    
    Args:
        title: 标题
        width: 横幅宽度
    """
    print("=" * width)
    print(title.center(width))
    print("=" * width)


def print_section(title: str, width: int = 60):
    """打印章节标题
    
    Args:
        title: 标题
        width: 分隔线宽度
    """
    print(f"\n{title}")
    print("-" * width)


def format_duration(seconds: float) -> str:
    """格式化时长
    
    Args:
        seconds: 秒数
        
    Returns:
        str: 格式化的时长字符串
    """
    if seconds < 60:
        return f"{seconds:.2f}秒"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}分{secs:.0f}秒"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}小时{minutes}分"


def print_monitor_hint(log_dir: str):
    """打印监控提示
    
    Args:
        log_dir: 日志目录
    """
    print(f"\n📁 日志目录: {log_dir}")
    print("💡 使用以下命令监控任务输出:")
    print(f"   tail -f {log_dir}/*/main.log                 # 监控所有算子的主日志")
    print(f"   ls -d {log_dir}/*/                          # 查看所有算子目录")
    print(f"   tree {log_dir} -L 2                         # 查看目录结构")
    print(f"   watch 'ls -d {log_dir}/*/ | wc -l'          # 查看完成的任务数")
    print()


def validate_environment():
    """验证环境配置"""
    
    # 检查API密钥
    if not os.environ.get('AIKG_DEEPSEEK_API_KEY') and not os.environ.get('AIKG_USE_MOCK'):
        logger.warning("未设置AIKG_DEEPSEEK_API_KEY且未启用Mock模式")


def parse_test_type(test_types: list) -> list:
    """解析测试类型参数
    
    Args:
        test_types: 测试类型字符串列表
        
    Returns:
        list: 标准化的测试类型列表
    """
    if isinstance(test_types, str):
        test_types = [test_types]
    return [test_type.lower() for test_type in test_types]


class ProgressTracker:
    """进度跟踪器"""
    
    def __init__(self, total: int):
        self.total = total
        self.completed = 0
        self.start_time = datetime.now()
    
    def update(self, increment: int = 1):
        """更新进度
        
        Args:
            increment: 增量
        """
        self.completed += increment
        self._print_progress()
    
    def _print_progress(self):
        """打印进度信息"""
        if self.total == 0:
            return
        
        progress = self.completed / self.total
        elapsed = (datetime.now() - self.start_time).total_seconds()
        
        if self.completed > 0:
            eta = elapsed / self.completed * (self.total - self.completed)
            eta_str = format_duration(eta)
        else:
            eta_str = "计算中..."
        
        print(f"\r进度: {self.completed}/{self.total} ({progress:.1%}) - "
              f"已用时: {format_duration(elapsed)} - "
              f"预计剩余: {eta_str}", end='', flush=True)
    
    def finish(self):
        """完成进度跟踪"""
        total_time = (datetime.now() - self.start_time).total_seconds()
        print(f"\n✅ 完成! 总用时: {format_duration(total_time)}")