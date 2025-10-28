# Copyright 2025 Huawei Technologies Co., Ltd

import os
import json
import re
from typing import Dict, Any, Tuple, List

from ai_kernel_generator.core.agent.agent_base import AgentBase
from ai_kernel_generator.utils.hardware_utils import get_hardware_doc


class GraphPlanAgent(AgentBase):
    """
    GraphPlanAgent（继承 AgentBase）

    - 输入：framework code 与 task_info
    - 输出：生成带 PART[N] 标记的融合代码（code0）以及每个 PART 的独立代码
    - 工作流：
      1. 使用 split_prompt 生成带 PART[N]: LLM_HINT_START/END 标记的 code0
      2. 解析 PART 标记，识别融合单元
      3. 使用 part_prompt 为每个 PART 生成独立的可执行代码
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

        # 加载两个模板：split模板（生成带PART标记的code0）、part模板（拆分单个PART）
        self.split_prompt = self.load_template("graph_plan/graph_plan_split.j2")
        self.part_prompt = self.load_template("graph_plan/graph_plan_split_part.j2")

    def _parse_parts(self, code: str) -> List[Tuple[int, int, int]]:
        """
        解析代码中的PART标记
        
        Args:
            code: 带PART标记的完整代码
            
        Returns:
            List[(part_id, start_line, end_line), ...] 
            例如：[(1, 10, 15), (2, 20, 25)]
        """
        lines = code.split('\n')
        parts = []
        current_part = None
        
        for i, line in enumerate(lines):
            # 匹配 # PART[N]: LLM_HINT_START
            if re.search(r'#\s*PART\[(\d+)\]:\s*LLM_HINT_START', line):
                match = re.search(r'PART\[(\d+)\]', line)
                if match:
                    part_id = int(match.group(1))
                    current_part = (part_id, i)
            # 匹配 # PART[N]: LLM_HINT_END
            elif re.search(r'#\s*PART\[(\d+)\]:\s*LLM_HINT_END', line):
                if current_part:
                    parts.append((current_part[0], current_part[1], i))
                    current_part = None
        
        return parts

    def _extract_part_code(self, code: str, start_line: int, end_line: int) -> str:
        """
        提取指定行范围的PART代码
        
        Args:
            code: 完整代码
            start_line: PART起始行（包含）
            end_line: PART结束行（包含）
            
        Returns:
            PART的代码片段（包含START和END标记）
        """
        lines = code.split('\n')
        part_lines = lines[start_line:end_line + 1]
        return '\n'.join(part_lines)

    async def run(self, task_info: Dict[str, Any]) -> Tuple[str, str, str]:
        from .strategies.registry import load_strategies
        import logging
        
        logger = logging.getLogger(__name__)

        # ========== 阶段1：生成带PART标记的融合代码（code0） ==========
        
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
        
        # 生成启用和禁用的策略列表
        enabled_strategies_list = list(strategies.keys()) if strategies else []
        
        # 获取所有可用策略（从目录读取）
        from pathlib import Path
        strategy_dir = Path(__file__).parent / "strategies" / self.arch
        all_available_strategies = []
        if strategy_dir.exists():
            all_available_strategies = [f.stem for f in strategy_dir.glob("*.md")]
        
        disabled_strategies_list = [s for s in all_available_strategies if s not in enabled_strategies_list]
        
        # 格式化策略列表
        enabled_strategies_str = ", ".join(enabled_strategies_list) if enabled_strategies_list else "无"
        disabled_strategies_str = ", ".join(disabled_strategies_list) if disabled_strategies_list else "无"

        # 获取硬件信息
        try:
            hardware_docs = get_hardware_doc(self.backend, self.arch)
        except Exception as e:
            logger.warning(f"获取硬件文档失败: {e}，将使用空字符串")
            hardware_docs = ""

        # 第一次LLM调用：使用split_prompt生成code0（带PART标记）
        logger.info("=== 阶段1：生成带PART标记的融合代码（code0） ===")
        logger.info(f"启用的策略: {enabled_strategies_str}")
        logger.info(f"禁用的策略: {disabled_strategies_str}")
        
        input_data = {
            "op_name": self.op_name,
            "task_desc": self.task_desc,
            "framework": self.framework,
            "backend": self.backend,
            "arch": self.arch,
            "original_code": framework_code,
            "strategy_doc": all_strategies_text,
            "enabled_strategies": enabled_strategies_str,
            "disabled_strategies": disabled_strategies_str,
            "hardware_docs": hardware_docs,
            "arch_name": self.arch,
            "format": "json",
        }

        content, formatted_prompt, reasoning_content = await self.run_llm(
            self.split_prompt, input_data, self.model_config.get("graph_plan", "default")
        )

        # 解析code0
        code0 = self._parse_llm_output(content, logger)
        if not code0:
            logger.error("生成code0失败")
            task_info["graph_plan_code"] = ""
            task_info["split_codes"] = []
            result = {"code": ""}
            return json.dumps(result, ensure_ascii=False), formatted_prompt, reasoning_content
        
        logger.info(f"✅ code0生成成功，长度: {len(code0)} 字符")
        task_info["graph_plan_code"] = code0
        
        # ========== 阶段2：解析PART标记 ==========
        logger.info("=== 阶段2：解析PART标记 ===")
        parts = self._parse_parts(code0)
        logger.info(f"找到 {len(parts)} 个PART: {[(p[0], p[1], p[2]) for p in parts]}")
        
        if not parts:
            logger.warning("未找到任何PART标记，跳过拆分")
            task_info["split_codes"] = []
            result = {"code": code0}
            return json.dumps(result, ensure_ascii=False), formatted_prompt, reasoning_content
        
        # ========== 阶段3：为每个PART生成独立代码 ==========
        logger.info("=== 阶段3：为每个PART生成独立代码 ===")
        split_codes = []
        
        for part_id, start_line, end_line in parts:
            logger.info(f"处理 PART[{part_id}] (行 {start_line}-{end_line})")
            
            # 提取PART代码片段
            part_code = self._extract_part_code(code0, start_line, end_line)
            
            # 调用LLM生成独立代码
            part_input_data = {
                "op_name": self.op_name,
                "part_id": part_id,
                "framework": self.framework,
                "full_code": code0,
                "part_code": part_code,
            }
            
            part_content, _, _ = await self.run_llm(
                self.part_prompt, part_input_data, self.model_config.get("graph_plan", "default")
            )
            
            # 解析拆分后的代码
            split_code = self._parse_llm_output(part_content, logger)
            if split_code:
                split_codes.append(split_code)
                logger.info(f"✅ PART[{part_id}] 拆分成功，长度: {len(split_code)} 字符")
            else:
                logger.warning(f"⚠️ PART[{part_id}] 拆分失败")
                split_codes.append(f"# ERROR: Failed to split PART[{part_id}]")
        
        logger.info(f"=== 完成：生成了 {len(split_codes)} 个独立代码 ===")
        task_info["split_codes"] = split_codes
        
        # 生成DSL实现代码（wrapper调用Model）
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

        result = {"code": code0, "split_codes": split_codes}
        return json.dumps(result, ensure_ascii=False), formatted_prompt, reasoning_content
    
    def _parse_llm_output(self, content: str, logger) -> str:
        """
        解析LLM输出，提取JSON中的code字段
        
        Args:
            content: LLM原始输出
            logger: 日志对象
            
        Returns:
            解析后的代码字符串，失败返回空字符串
        """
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
            return parsed.get("code", "")
        except Exception as e:
            logger.warning(f"Failed to parse LLM output as JSON: {e}, using raw content")
            # 如果不是JSON，就直接当作代码
            return content



