#!/usr/bin/env python3
"""测试新的日志目录结构"""

import os
import sys
import asyncio

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from run_benchmark import main
import argparse


async def test_log_structure():
    """测试日志目录结构"""
    
    # 创建测试参数
    args = argparse.Namespace(
        test_type='examples',
        indices=[1, 2],  # 只测试前两个算子
        html_report=False,
        min_pass_rate=0.0
    )
    
    print("开始测试日志目录结构...")
    print("=" * 60)
    
    # 运行测试
    result = await main(args)
    
    print("\n测试完成！")
    return result


if __name__ == "__main__":
    try:
        exit_code = asyncio.run(test_log_structure())
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n测试被用户中断")
        sys.exit(130)
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)