#!/usr/bin/env python3
"""Air后端Benchmark测试主程序 - 简化版"""

import os
os.environ['AIKG_LOG_LEVEL'] = '0'
import sys
import asyncio
import argparse
from datetime import datetime

# 将当前目录添加到sys.path的最前面，优先使用本地模块
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# 导入各个模块
from config import (
    setup_environment, get_benchmark_indices,
    FRAMEWORK, DSL, BACKEND, ARCH, USE_MOCK
)
from task_manager import TaskManager
from result_processor import ResultProcessor
from air_utils import (
    create_log_directory, setup_logging, print_banner,
    print_monitor_hint, validate_environment, parse_test_type,
    ProgressTracker
)


async def main(args):
    """主函数"""
    # 打印启动信息
    print_banner("🧪 Air后端Benchmark测试")
    
    # 显示配置信息
    print("测试配置:")
    print(f"- Framework: {FRAMEWORK}")
    print(f"- DSL: {DSL}")
    print(f"- Backend: {BACKEND}")
    print(f"- Architecture: {ARCH}")
    print(f"- Mock模式: {USE_MOCK}")
    print(f"- 测试类型: {', '.join(args.test_type) if args.test_type else 'default'}")
    
    # 设置环境
    setup_environment()
    validate_environment()
    
    # 获取测试索引
    if args.indices:
        # 使用命令行指定的索引
        benchmark_indices = args.indices
        print(f"- 使用指定索引: {benchmark_indices}")
    else:
        # 根据测试类型获取索引
        test_types = parse_test_type(args.test_type) if args.test_type else None
        benchmark_indices = get_benchmark_indices(test_types)
        print(f"- Benchmark索引: {benchmark_indices}")
    
    print("=" * 80)
    
    # 创建日志目录
    log_dir = create_log_directory()
    setup_logging(log_file=f"{log_dir}/main.log")
    
    # 创建任务管理器
    task_manager = TaskManager(log_dir)
    
    # 创建任务
    tasks = task_manager.create_tasks_from_benchmarks(benchmark_indices)
    if not tasks:
        print("❌ 没有成功创建任何任务")
        return 1
    
    # 显示监控提示
    print_monitor_hint(log_dir)
    
    # 创建进度跟踪器
    progress_tracker = ProgressTracker(len(tasks))
    
    # 运行所有任务
    start_time = datetime.now()
    results = await task_manager.run_all_tasks()
    end_time = datetime.now()
    
    # 完成进度跟踪
    progress_tracker.finish()
    
    # 处理结果
    result_processor = ResultProcessor(log_dir)
    result_processor.process_results(results)
    
    # 打印结果
    result_processor.print_results()
    
    # 保存结果摘要
    result_processor.save_summary(task_manager.tasks)
    
    # 生成HTML报告
    if args.html_report:
        result_processor.generate_html_report()
    
    # 显示执行时间
    duration = (end_time - start_time).total_seconds()
    print(f"\n⏱️  总执行时间: {duration:.2f}秒")
    
    # 获取统计信息
    stats = result_processor.calculate_statistics()
    print(f"\n✅ 测试完成! 通过率: {stats['pass_rate']:.2%}")
    
    return 0 if stats['pass_rate'] >= args.min_pass_rate else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Air后端Benchmark测试')
    parser.add_argument('--test-type', type=str, nargs='+',
                       help='测试类型: activation, reduce, norm, loss, pooling, cumsum (支持多个)', default=['examples'])
    parser.add_argument('--indices', type=int, nargs='+',
                       help='指定要测试的benchmark索引')
    parser.add_argument('--html-report', action='store_true',
                       help='生成HTML格式的测试报告')
    parser.add_argument('--min-pass-rate', type=float, default=0.0,
                       help='最小通过率要求（0-1之间），低于此值将返回非零退出码')
    
    args = parser.parse_args()
    
    try:
        exit_code = asyncio.run(main(args))
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⚠️  测试被用户中断")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)