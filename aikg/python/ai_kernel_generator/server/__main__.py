#!/usr/bin/env python3
"""AIKG Server 启动入口 - 支持 python -m ai_kernel_generator.server 方式启动"""

import argparse
import sys
import uvicorn


def main():
    """主函数：解析命令行参数并启动服务器"""
    parser = argparse.ArgumentParser(
        description="AIKG Server - AI Kernel Generator 服务器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用默认配置启动
  python -m ai_kernel_generator.server
  
  # 指定端口启动
  python -m ai_kernel_generator.server --port 8777
        """
    )
    
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="服务器绑定的主机地址 (默认: 0.0.0.0)"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=8777,
        help="服务器绑定的端口号 (默认: 8777)"
    )
    
    args = parser.parse_args()
    
    # 打印启动信息
    print("=" * 60)
    print("AIKG Server - AI Kernel Generator 服务器")
    print("=" * 60)
    print(f"服务器地址: http://{args.host}:{args.port}")
    print(f"API 文档: http://{args.host}:{args.port}/docs")
    print("=" * 60)
    
    try:
        # 启动 uvicorn 服务器
        uvicorn.run(
            "ai_kernel_generator.server.main:app",
            host=args.host,
            port=args.port
        )
    except KeyboardInterrupt:
        print("\n服务器已停止")
        sys.exit(0)
    except Exception as e:
        print(f"\n服务器启动失败: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
