# Copyright 2025 Huawei Technologies Co., Ltd

import os
from pathlib import Path
from typing import Dict, Any, List


def load_strategies(backend: str, arch: str, framework: str, config: Dict[str, Any]) -> Dict[str, str]:
    """
    策略装载入口：从 strategies/{arch}/ 目录加载策略文档
    
    目录结构:
        strategies/
        ├── cpu/
        │   ├── elemwise_fusion.md
        │   └── other_strategy.md
        ├── a100/
        │   └── elemwise_fusion.md
        └── ascend910b4/
            └── elemwise_fusion.md
    
    Args:
        backend: 后端名称
        arch: 架构名称
        framework: 框架名称
        config: 配置字典，可包含 graph_plan.enabled_strategies 字段
    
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
    
    # 获取启用的策略列表（如果配置中指定）
    graph_plan_config = config.get("graph_plan", {})
    enabled_strategies = graph_plan_config.get("enabled_strategies", None)
    
    import logging
    logger = logging.getLogger(__name__)
    
    # 读取该架构目录下的所有.md文件
    for md_file in strategy_dir.glob("*.md"):
        strategy_name = md_file.stem  # 文件名（不含扩展名）
        
        # 如果指定了 enabled_strategies，只加载列表中的策略
        if enabled_strategies is not None:
            if strategy_name not in enabled_strategies:
                logger.info(f"跳过策略 {strategy_name}（未在 enabled_strategies 中）")
                continue
        
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                strategies[strategy_name] = f.read()
                logger.info(f"✅ 加载策略: {strategy_name}")
        except Exception as e:
            logger.warning(f"Failed to load strategy {md_file}: {e}")
    
    if enabled_strategies is not None:
        logger.info(f"策略加载完成：启用 {len(strategies)}/{len(enabled_strategies)} 个策略")
    else:
        logger.info(f"策略加载完成：加载所有可用策略（共 {len(strategies)} 个）")
    
    return strategies


