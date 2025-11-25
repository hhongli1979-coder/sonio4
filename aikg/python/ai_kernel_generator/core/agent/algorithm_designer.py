# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Algorithm Designer Agent - 为NPU算子设计多个算法方案
"""

import logging
import os
from datetime import datetime
from typing import List, Dict, Any
from ai_kernel_generator.core.agent.agent_base import AgentBase
from ai_kernel_generator.utils.common_utils import ParserFactory

logger = logging.getLogger(__name__)


class AlgorithmDesigner(AgentBase):
    """
    Algorithm Designer Agent - 根据任务描述设计多个算法方案
    
    功能：
    1. 接收任务描述（算子需求）
    2. 使用LLM进行数学建模、硬件特性映射、算法空间探索
    3. 生成多个独立的算法方案（每个方案包含完整的算法步骤和伪代码）
    4. 返回结构化的方案列表
    """
    
    def __init__(
        self,
        op_name: str,
        task_desc: str,
        hardware: str = "Ascend910B4",
        dsl: str = "triton",
        config: dict = None,
    ):
        """初始化Algorithm Designer Agent
        
        Args:
            op_name: 算子名称
            task_desc: 任务描述（包含输入输出、计算逻辑等）
            hardware: 硬件平台
            dsl: DSL类型
            config: 配置字典
        """
        self.op_name = op_name
        self.task_desc = task_desc
        self.hardware = hardware
        self.dsl = dsl
        self.llm_step_count = 0
        
        if not config:
            raise ValueError("config is required for AlgorithmDesigner")
        
        self.model_config = config.get("agent_model_config", {})
        
        context = {
            "agent_name": "algorithm_designer",
            "dsl": self.dsl,
            "op_name": self.op_name,
            "hardware": self.hardware,
        }
        super().__init__(context=context, config=config)
        
        # 创建解析器
        self.designer_parser = ParserFactory.get_algorithm_designer_parser()
        self.format_instructions = self.designer_parser.get_format_instructions()
        
        # 加载模板
        self.designer_prompt = self.load_template("algorithm/design_algorithms.j2")
        
        logger.debug(f"Algorithm Designer Agent initialized for {op_name} on {hardware}")
    
    async def run(self) -> List[Dict[str, Any]]:
        """执行算法设计，返回多个算法方案
        
        Returns:
            List[Dict[str, Any]]: 算法方案列表，每个方案包含：
                - name: 方案名称
                - core_idea: 核心思路
                - algorithm_description: 算法描述（步骤列表）
                - pseudocode: 算法伪代码
                - complexity: 实现复杂度（简单/中等/复杂）
        """
        logger.info(f"Designing algorithms for {self.op_name} on {self.hardware}")
        
        # 构建输入数据
        input_data = {
            "op_name": self.op_name,
            "task_desc": self.task_desc,
            "hardware": self.hardware,
            "format_instructions": self.format_instructions,
        }
        
        # 更新context
        self.llm_step_count += 1
        to_update_context = {
            "agent_name": "algorithm_designer",
            "hash": f"algorithm_designer_{self.op_name}",
            "task_id": "",
            "step": self.llm_step_count,
        }
        self.context.update(to_update_context)
        
        # 获取模型配置
        model_config = self.model_config.get("algorithm_designer") or self.model_config.get("default")
        if not model_config:
            raise ValueError("No model config found for algorithm_designer")
        
        # 执行LLM设计
        try:
            content, formatted_prompt, reasoning = await self.run_llm(
                self.designer_prompt, input_data, model_config
            )
            
            # 保存LLM调用记录（用于调试）
            self._save_llm_record(formatted_prompt, content, reasoning)
            
            # 解析结果
            try:
                parsed_result = ParserFactory.robust_parse(content, self.designer_parser)
                
                # 提取方案列表
                solutions = []
                for solution in parsed_result.solutions:
                    solutions.append({
                        "name": solution.name,
                        "core_idea": solution.core_idea,
                        "algorithm_description": solution.algorithm_description,
                        "pseudocode": solution.pseudocode,
                        "complexity": solution.complexity,
                    })
                
                if solutions:
                    logger.info(f"Generated {len(solutions)} algorithm solutions for {self.op_name}")
                    for i, sol in enumerate(solutions, 1):
                        logger.debug(f"  Solution {i}: {sol['name']} (complexity: {sol['complexity']})")
                    return solutions
                else:
                    logger.warning("No solutions generated by LLM")
                    return []
                    
            except Exception as parse_error:
                logger.error(f"Failed to parse algorithm designer result: {parse_error}")
                logger.debug(f"Raw LLM output:\n{content}")
                raise
                
        except Exception as e:
            logger.error(f"Failed to run algorithm designer LLM: {e}")
            raise
    
    def _save_llm_record(self, formatted_prompt: str, content: str, reasoning: str):
        """保存LLM调用记录到文件
        
        Args:
            formatted_prompt: 格式化后的prompt
            content: LLM输出内容
            reasoning: 推理内容（如果有）
        """
        try:
            # 创建日志目录
            log_dir = os.path.join(os.getcwd(), "algorithm_designer_logs")
            os.makedirs(log_dir, exist_ok=True)
            
            # 生成文件名（带时间戳）
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.op_name}_{timestamp}"
            
            # 保存prompt
            prompt_file = os.path.join(log_dir, f"{filename}_prompt.txt")
            with open(prompt_file, 'w', encoding='utf-8') as f:
                f.write(formatted_prompt)
            logger.info(f"Saved prompt to: {prompt_file}")
            
            # 保存reasoning（如果有）
            if reasoning:
                reasoning_file = os.path.join(log_dir, f"{filename}_reasoning.txt")
                with open(reasoning_file, 'w', encoding='utf-8') as f:
                    f.write(reasoning)
                logger.info(f"Saved reasoning to: {reasoning_file}")
            
            # 保存content
            content_file = os.path.join(log_dir, f"{filename}_content.txt")
            with open(content_file, 'w', encoding='utf-8') as f:
                f.write(content)
            logger.info(f"Saved content to: {content_file}")
            
        except Exception as e:
            logger.warning(f"Failed to save LLM record: {e}")

