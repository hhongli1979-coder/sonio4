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
import asyncio
from typing import Tuple
from ai_kernel_generator.utils.common_utils import ParserFactory
from ai_kernel_generator.core.agent.agent_base import AgentBase

logger = logging.getLogger(__name__)


class CodeSimplifier(AgentBase):
    def __init__(self, simplified_code: str, impl_type_code:str, simplified_type: str="AscendC",
                 impl_type: str="triton", model_config: str="deepseek_r1_default"):
        self.simplified_code = simplified_code
        self.impl_type_code = impl_type_code
        self.simplified_type = simplified_type
        self.impl_type = impl_type
        self.model_config = model_config

        agent_name = f"CodeSimplifier -- [simplified_type] {self.simplified_type}"
        super().__init__(agent_name=agent_name)

        # 初始化解析器
        self.code_parser = ParserFactory.get_code_parser()
        self.format_instructions = self.code_parser.get_format_instructions()

        # 初始化Triton生成模板
        if simplified_type == "AscendC":
            self.simplified_prompt = self.load_template("code_simplify/ascendc_simplify_template.j2")
        else:
            raise ValueError("仅支持后端编译器为AscendC")

        # 初始化输入配置
        self.simplified_input = {
            "simplified_str": self.simplified_code,
            "impl_type": self.impl_type,
            "impl_type_code": self.impl_type_code,
            "format_instructions": self.format_instructions,
        }


    def run(self) -> Tuple[str, str, str]:
        """
        运行代码简化器，生成简化后的代码。

        Returns:
            Tuple[str, str, str]: 简化后的代码、简化后的代码的解析结果、LLM的调用信息。
        """
        return asyncio.run(self.run_llm(self.simplified_prompt, self.simplified_input, self.model_config))
