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

import logging
from typing import Tuple
from pathlib import Path
from langchain.prompts import PromptTemplate
from ai_kernel_generator.utils.common_utils import ParserFactory, get_md5_hash
from ai_kernel_generator.core.agent.agent_base import AgentBase
from ai_kernel_generator import get_project_root

logger = logging.getLogger(__name__)

CURR_DIR = Path(get_project_root()).parent.parent / "tools" / "triton2torch"

class Triton2TorchConverter(AgentBase):
    def __init__(self, triton_code: str, model_config: dict):
        """
        将Triton代码转换为Torch代码

        Args:
            triton_code (str): Triton代码字符串
            model_config (dict): 模型配置字典
        """
        self.triton_code = triton_code
        self.model_config = model_config

        context = {
            "agent_name": "triton2torch_converter"
        }
        super().__init__(context=context)

        self.converter_parser = ParserFactory.get_converter_parser()
        self.format_instructions = self.converter_parser.get_format_instructions()

        # 初始化转换模板
        template_str = self.read_file(str(CURR_DIR / "triton2torch_converter_template.j2"))
        self.converter_prompt = PromptTemplate(
            template=template_str,
            template_format="jinja2"
        )
        # 构建输入数据
        self.converter_input = {
            "triton_code": self.triton_code,
            "format_instructions": self.format_instructions,
        }

    async def run(self) -> Tuple[str, str, str]:
        """执行Triton代码到Torch代码的转换

        Args:
            task_info: 任务信息字典，包含当前所有代码和状态

        Returns:
            Tuple[str, str, str]: 转换后的Torch代码、提示信息和推理过程
        """
        try:
            # 执行LLM生成前更新context
            to_update_details = {
                "agent_name": "triton2torch_converter",
                "hash": get_md5_hash(triton_code=self.triton_code)
            }
            self.context.update(to_update_details)

            # 执行LLM生成
            return await self.run_llm(self.converter_prompt, self.converter_input, self.model_config.get("triton2torch_converter", "vllm_deepseek_r1_default"))
        except Exception as e:
            logger.error(f"Exception in Triton2TorchConverter.run: {type(e).__name__}: {e}")
            raise
