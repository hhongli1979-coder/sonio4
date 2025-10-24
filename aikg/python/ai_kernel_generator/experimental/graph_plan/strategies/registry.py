# Copyright 2025 Huawei Technologies Co., Ltd

import os
from pathlib import Path
from typing import Dict, Any, List


def load_strategies(backend: str, arch: str, framework: str, config: Dict[str, Any]) -> Dict[str, str]:
    """
    策略装载入口：从 strategies/{arch}/ 目录加载所有策略文档
    
    目录结构:
        strategies/
        ├── cpu/
        │   ├── elemwise_fusion.md
        │   └── other_strategy.md
        ├── a100/
        │   └── elemwise_fusion.md
        └── ascend910b4/
            └── elemwise_fusion.md
    
    Returns:
        Dict[str, str]: {策略名: 策略文档内容}
    """
    strategies: Dict[str, str] = {}
    
    # 获取策略目录
    current_dir = Path(__file__).parent
    strategy_dir = current_dir / arch
    
    if not strategy_dir.exists():
        # 如果没有对应架构的目录，尝试通用目录或返回空
        return strategies
    
    # 读取该架构目录下的所有.md文件
    for md_file in strategy_dir.glob("*.md"):
        strategy_name = md_file.stem  # 文件名（不含扩展名）
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                strategies[strategy_name] = f.read()
        except Exception as e:
            import logging
            logging.warning(f"Failed to load strategy {md_file}: {e}")
    
    return strategies


