#!/usr/bin/env python3
"""
DSL文档结构校验脚本

功能：检查DSL文档目录是否包含必需的文件
"""

import os
import sys
from pathlib import Path
import argparse


class DSLDocsValidator:
    """DSL文档校验器"""
    
    # 必需文件
    REQUIRED_FILES = [
        "basic_docs.md",
    ]
    
    # 推荐文件/目录
    RECOMMENDED_ITEMS = [
        "api/api.md",
        "suggestion_docs.md",
        "examples/",
    ]
    
    def __init__(self, docs_dir: str):
        self.docs_dir = Path(docs_dir)
        self.errors = []
        self.warnings = []
        
    def validate(self) -> bool:
        """执行校验"""
        if not self.docs_dir.exists():
            self.errors.append(f"文档目录不存在: {self.docs_dir}")
            return False
            
        if not self.docs_dir.is_dir():
            self.errors.append(f"路径不是目录: {self.docs_dir}")
            return False
        
        # 检查必需文件
        self._check_required_files()
        
        # 检查推荐文件
        self._check_recommended_items()
        
        return len(self.errors) == 0
    
    def _check_required_files(self):
        """检查必需文件"""
        for file_path in self.REQUIRED_FILES:
            full_path = self.docs_dir / file_path
            if not full_path.exists():
                self.errors.append(f"缺少必需文件: {file_path}")
    
    def _check_recommended_items(self):
        """检查推荐文件/目录"""
        for item_path in self.RECOMMENDED_ITEMS:
            full_path = self.docs_dir / item_path
            if not full_path.exists():
                self.warnings.append(f"缺少推荐项: {item_path}")
    
    def print_report(self):
        """打印校验报告"""
        print(f"\n{'='*60}")
        print(f"DSL文档校验报告")
        print(f"{'='*60}")
        print(f"文档目录: {self.docs_dir}")
        print(f"{'-'*60}")
        
        if not self.errors and not self.warnings:
            print("✅ 校验通过！文档结构完整。")
        else:
            if self.errors:
                print(f"\n❌ 错误 ({len(self.errors)}):")
                for error in self.errors:
                    print(f"  - {error}")
            
            if self.warnings:
                print(f"\n⚠️  警告 ({len(self.warnings)}):")
                for warning in self.warnings:
                    print(f"  - {warning}")
        
        print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="校验DSL文档目录结构",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python validate_dsl_docs.py ../python/ai_kernel_generator/resources/docs/triton_docs
  python validate_dsl_docs.py --docs-dir ./my_new_dsl_docs
        """
    )
    
    parser.add_argument(
        'docs_dir',
        nargs='?',
        help='DSL文档目录路径'
    )
    
    parser.add_argument(
        '--docs-dir',
        dest='docs_dir_alt',
        help='DSL文档目录路径（替代位置参数）'
    )
    
    args = parser.parse_args()
    
    # 获取文档目录路径
    docs_dir = args.docs_dir or args.docs_dir_alt
    
    if not docs_dir:
        parser.print_help()
        sys.exit(1)
    
    # 执行校验
    validator = DSLDocsValidator(docs_dir)
    success = validator.validate()
    validator.print_report()
    
    # 返回退出码
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

