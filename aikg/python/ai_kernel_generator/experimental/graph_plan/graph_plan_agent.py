# Copyright 2025 Huawei Technologies Co., Ltd

import os
import json
from typing import Dict, Any, Tuple

from ai_kernel_generator.core.agent.agent_base import AgentBase
from ai_kernel_generator.utils.hardware_utils import get_hardware_doc


class GraphPlanAgent(AgentBase):
    """
    GraphPlanAgent（继承 AgentBase）

    - 输入：framework code 与 task_info
    - 输出：在代码中注入 LLM_HINT 注释块，不改变语义（策略允许时可轻微顺序调整）
    - 接口：run(task_info) -> (result_json, prompt, reasoning)
    """

    def __init__(
        self,
        op_name: str,
        task_desc: str,
        dsl: str,
        framework: str,
        backend: str,
        arch: str = "",
        workflow_config_path: str | None = None,
        config: Dict[str, Any] | None = None,
    ) -> None:
        if not config:
            raise ValueError("config is required for GraphPlanAgent")

        self.op_name = op_name
        self.task_desc = task_desc
        self.dsl = dsl
        self.framework = framework
        self.backend = backend
        self.arch = arch
        self.workflow_config_path = workflow_config_path
        self.config = config
        self.model_config = config.get("agent_model_config", {})

        context = {
            "dsl": dsl,
            "op_name": op_name,
            "framework": framework,
            "backend": backend,
            "arch": arch,
            "task_desc": task_desc,
        }
        super().__init__(context=context, config=config)

        # 使用标准的 load_template 方法加载模板（返回 langchain PromptTemplate）
        self.plan_prompt = self.load_template("graph_plan/graph_plan.j2")

    async def run(self, task_info: Dict[str, Any]) -> Tuple[str, str, str]:
        from .strategies.registry import load_strategies
        import logging
        
        logger = logging.getLogger(__name__)

        # 输入代码来源：从 task_desc 中获取framework code
        framework_code = self.task_desc

        # 加载该架构的所有策略文档
        strategies = load_strategies(
            backend=self.backend,
            arch=self.arch,
            framework=self.framework,
            config=self.config,
        )
        
        # 合并所有策略文档
        all_strategies_text = "\n\n".join([
            f"### 策略: {name}\n{content}" 
            for name, content in strategies.items()
        ]) if strategies else "无可用策略文档"

        # 获取硬件信息
        try:
            hardware_docs = get_hardware_doc(self.backend, self.arch)
        except Exception as e:
            logger.warning(f"获取硬件文档失败: {e}，将使用空字符串")
            hardware_docs = ""

        # 始终调用真实 LLM
        input_data = {
            "op_name": self.op_name,
            "task_desc": self.task_desc,
            "framework": self.framework,
            "backend": self.backend,
            "arch": self.arch,
            "original_code": framework_code,
            "strategy_doc": all_strategies_text,
            "hardware_docs": hardware_docs,
            "arch_name": self.arch,
            "format": "json",  # 明确要求返回JSON
        }

        content, formatted_prompt, reasoning_content = await self.run_llm(
            self.plan_prompt, input_data, self.model_config.get("graph_plan", "default")
        )

        new_code = None
        try:
            # 移除可能的 markdown 代码块标记
            content_cleaned = content.strip()
            if content_cleaned.startswith("```json"):
                content_cleaned = content_cleaned[7:]
            if content_cleaned.startswith("```"):
                content_cleaned = content_cleaned[3:]
            if content_cleaned.endswith("```"):
                content_cleaned = content_cleaned[:-3]
            content_cleaned = content_cleaned.strip()
            
            # 解析 JSON
            parsed = json.loads(content_cleaned)
            new_code = parsed.get("code", None)
        except Exception as e:
            logger.warning(f"Failed to parse LLM output as JSON: {e}, using raw content")
            # 如果不是JSON，就直接当作代码
            new_code = content

        new_code = new_code or ""

        task_info["graph_plan_code"] = new_code
        
        # 生成DSL实现代码（wrapper调用Model）
        # 对于GraphPlan，我们生成一个简单的wrapper，实际调用Model
        impl_func_name = f"{self.op_name}_{self.dsl}_{self.framework}"
        dsl_code = f"""# DSL Implementation (wrapper for Model)
from {self.op_name}_{self.framework} import Model

# 创建Model实例
_model = Model()

def {impl_func_name}(*args, **kwargs):
    \"\"\"
    {self.dsl.upper()} 实现（实际调用torch Model）
    GraphPlan生成的优化建议wrapper
    \"\"\"
    return _model(*args, **kwargs)
"""
        task_info["coder_code"] = dsl_code

        result = {"code": new_code}
        return json.dumps(result, ensure_ascii=False), formatted_prompt, reasoning_content



