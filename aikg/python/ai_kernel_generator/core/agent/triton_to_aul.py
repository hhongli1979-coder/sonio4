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
import os
from typing import Tuple
from langchain.prompts import PromptTemplate
from ai_kernel_generator.core.agent.agent_base import AgentBase
from ai_kernel_generator.utils.common_utils import ParserFactory, remove_copyright_from_text
from ai_kernel_generator.core.agent.aul_designer import get_aul_base_doc, get_cpu_info

logger = logging.getLogger(__name__)

HARDWARE_DOC = "hardware/Ascend910B4.md"
MODEL_NAME = "deepseek_r1_default"

TEMPLATE = """
你是一个专业的高性能计算代码转换专家，专门负责将Triton代码转换为AUL (AI Unity Language) 代码。

**任务**：将以下Triton代码转换为等效的AUL代码

**算子名称**：
{op_name}

**Triton代码**：
{triton_code}

**AUL语法规范**：
{aul_spec}

**硬件信息**：
{hardware_info}

**转换规则**：
1. **内存管理转换**：
   - Triton指针参数 → AUL TensorPtr
   - tl.load/tl.store → U.data_copy
   - Triton寄存器 → AUL VecBuf中的Tile

2. **并行化转换**：
   - tl.program_id() → U.get_core_idx()
   - Triton网格启动配置 → AUL多核并行设置
   - 程序ID计算偏移 → AUL核间数据分配

3. **计算操作转换**：
   - 基本运算(+, -, *, /) → U.vbinary_op
   - tl.exp/tl.log/tl.sqrt等 → U.vunary_op
   - tl.sum/tl.max/tl.min等 → U.vreduce_op  
   - tl.dot → U.matmul_op

4. **数据类型转换**：
   - 自动推断输入输出的数据类型
   - 使用U.float16/U.float32/U.int32等

**要求**：
- 生成完整的AUL代码，包括函数签名、内存分配、计算逻辑、数据搬运等
- 确保代码符合AUL语法规范
- 包含合理的切分策略和多核并行设置
- 添加必要的host侧调用代码

**使用中文进行分析**
**请按照以下格式输出结果，仅返回JSON格式**：
{format_instructions}
"""

class TritonToAULConverter(AgentBase):
    def __init__(self, op_name: str, log_dir: str):
        """
        初始化转换器
        
        Args:
            op_name: 算子名称
            log_dir: 文件存储目录
        """
        self.op_name = op_name
        self.log_dir = log_dir
        
        # 固定的配置参数
        self.impl_type = "triton"
        self.backend = "ascend"
        self.arch = "ascend910b4"
        
        agent_name = f"TritonToAULConverter -- [op_name] {self.op_name}"
        super().__init__(agent_name=agent_name)
        
        # 初始化解析器
        self.code_parser = ParserFactory.get_code_parser()
        self.format_instructions = self.code_parser.get_format_instructions()
        
        # 创建转换提示模板
        self.conversion_prompt = PromptTemplate.from_template(TEMPLATE)
        
        # 准备基础文档数据
        self.base_doc = {
            "op_name": self.op_name,
            "aul_spec": get_aul_base_doc(self.impl_type),
            "hardware_info": self.load_doc(HARDWARE_DOC),
            "format_instructions": self.format_instructions,
        }
            
    async def run(self, triton_code: str) -> Tuple[str, str, str]:
        """
        将Triton代码转换为AUL代码
        
        Args:
            triton_code: 输入的Triton代码
            
        Returns:
            tuple: (AUL代码, 格式化提示词, 推理内容)
        """
        # 清理版权信息
        triton_code = remove_copyright_from_text(triton_code)
        
        # 准备输入数据
        input_data = {
            "triton_code": triton_code,
            **self.base_doc
        }
        
        # 调用LLM进行转换
        try:
            content, formatted_prompt, reasoning_content = await self.run_llm(
                self.conversion_prompt, 
                input_data, 
                MODEL_NAME,
            )
            
            # 解析生成的代码
            parsed_result = ParserFactory.robust_parse(content, self.code_parser)
            if parsed_result and hasattr(parsed_result, 'code'):
                aul_code = parsed_result.code
            else:
                aul_code = content
            
            # 保存文件
            self._save_results(aul_code, formatted_prompt, reasoning_content)
                
            return aul_code, formatted_prompt, reasoning_content

        except Exception as e:
            logger.error(f"转换失败: {e}")
            return "", "", ""
    
    async def convert_file(self, triton_code: str) -> tuple:
        """
        异步转换文件
        
        Args:
            triton_code: triton代码内容
            
        Returns:
            tuple: (op_name, success_flag)
        """
        print(f"处理文件 {self.op_name}")
        try:
            aul_code, _, _ = await self.run(triton_code)
            return (self.op_name, True if aul_code else False)
        except Exception as e:
            print(f"转换失败 {self.op_name}: {e}")
            return (self.op_name, False)
    
    def _save_results(self, aul_code: str, formatted_prompt: str, reasoning_content: str):
        """
        保存转换结果到文件
        
        Args:
            aul_code: 生成的AUL代码
            formatted_prompt: 格式化的提示词
            reasoning_content: 推理内容
        """
        try:
            # 创建op_name文件夹
            output_dir = os.path.join(self.log_dir, self.op_name)
            os.makedirs(output_dir, exist_ok=True)
            
            # 保存AUL代码
            aul_file_path = os.path.join(output_dir, "aul_code.py")
            with open(aul_file_path, 'w', encoding='utf-8') as f:
                f.write(aul_code)
            
            # 保存格式化提示词
            prompt_file_path = os.path.join(output_dir, "formatted_prompt.txt")
            with open(prompt_file_path, 'w', encoding='utf-8') as f:
                f.write(formatted_prompt)
            
            # 保存推理内容
            reasoning_file_path = os.path.join(output_dir, "reasoning_content.txt")
            with open(reasoning_file_path, 'w', encoding='utf-8') as f:
                f.write(reasoning_content)
            
            logger.info(f"转换结果已保存到目录: {output_dir}")
            
        except Exception as e:
            logger.error(f"保存文件失败: {e}")
