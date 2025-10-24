# Copyright 2025 Huawei Technologies Co., Ltd

"""
GraphPlan 实验性子图规划组件。

目录结构：
- graph_plan_agent.py: GraphPlanAgent 的主体，负责读取 framework code，加载策略，生成带注释的优化建议代码。
- strategies/registry.py: 策略注册与装载接口（可按后端/arch 定制）。
- graph_plan_task.py: GraphPlanTask，继承 Task，接入 GraphPlanAgent 和 KernelVerifier。
- strategies/cpu/elemwise_fusion.md: 简要策略文档（仅用于测试）。
"""

__all__ = [
    "GraphPlanAgent",
    "GraphPlanTask",
]

from .graph_plan_agent import GraphPlanAgent  # noqa: E402
from .graph_plan_task import GraphPlanTask  # noqa: E402


