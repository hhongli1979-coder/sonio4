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
from typing import Tuple, List
from pathlib import Path

from ai_kernel_generator.utils.common_utils import ParserFactory, remove_copyright_from_text
from ai_kernel_generator.utils.parser_registry import create_step_parser
from ai_kernel_generator.utils.hardware_utils import get_hardware_doc
from ai_kernel_generator.utils.swft_docs_loader import get_swft_docs_content
from ai_kernel_generator.core.agent.agent_base import AgentBase
from ai_kernel_generator import get_project_root

logger = logging.getLogger(__name__)


def get_inspirations(inspirations: List[dict]) -> str:
    """
    将inspirations列表转换为字符串

    Args:
        inspirations: 包含字典的列表，每个字典格式为:
                     {'strategy_mode':xxx, 'impl_code':str, 'profile':float}

    Returns:
        str: 拼接后的字符串，包含所有impl_code和profile信息
    """
    if not inspirations:
        return ""

    result_parts = []

    for i, inspiration in enumerate(inspirations):
        if not isinstance(inspiration, dict):
            logger.warning(f"跳过非字典类型的inspiration: {type(inspiration)}")
            continue

        impl_code = inspiration.get('impl_code', '')
        profile = inspiration.get('profile', float('inf'))

        if impl_code:  # 只有当impl_code不为空时才添加
            # 处理profile信息，支持三元组格式
            if isinstance(profile, (list, tuple)) and len(profile) >= 3:
                gen_time, base_time, speedup = profile[0], profile[1], profile[2]
                profile_text = f"生成代码耗时: {gen_time:.4f}s, 基准代码耗时: {base_time:.4f}s, 加速比: {speedup:.2f}x"
            elif isinstance(profile, (list, tuple)) and len(profile) >= 1:
                profile_text = f"代码执行耗时: {profile[0]:.4f}s"
            else:
                profile_text = f"代码执行耗时: {profile:.4f}s" if profile != float('inf') else "代码执行耗时: N/A"

            inspiration_text = f"## Inspiration {i+1} {profile_text}\n"
            inspiration_text += f"代码：\n```\n{impl_code}\n```\n"
            result_parts.append(inspiration_text)

    return "\n".join(result_parts)


class Coder(AgentBase):
    def __init__(self, op_name: str, task_desc: str, dsl: str, framework: str, backend: str, arch: str = "", workflow_config_path: str = None, config: dict = None):
        self.op_name = op_name
        self.task_desc = remove_copyright_from_text(task_desc)
        self.dsl = dsl
        self.framework = framework
        self.backend = backend
        self.arch = arch
        self.workflow_config_path = workflow_config_path
        self.config = config
        self.codegen_step_count = 0
        self.api_step_count = 0

        # 从config中获取model_config
        if config:
            self.model_config = config.get("agent_model_config", {})
        else:
            raise ValueError("config is required for Coder")

        context = {
            "agent_name": "coder",
            "dsl": dsl,
            "op_name": op_name,
            "framework": framework,
            "backend": backend,
            "arch": arch,
            "task_desc": task_desc,
        }
        super().__init__(context=context, config=config)

        # 直接使用从workflow.yaml获取的coder解析器
        self.code_parser = create_step_parser("coder", self.workflow_config_path)
        if not self.code_parser:
            raise ValueError(
                "Failed to create coder parser from workflow config. Please check your workflow.yaml configuration.")
        self.format_instructions = self.code_parser.get_format_instructions()

        if "triton" in self.dsl:
            self.func_name = f"{self.op_name}_triton_{self.framework}"
        else:
            self.func_name = f"{self.op_name}_{self.dsl}_{self.framework}"

        # 初始化coder生成模板
        self.coder_prompt = self.load_template("coder/codegen.j2")
        self.api_docs_prompt = self.load_template("utils/api_gen_template.j2")
        self.dsl_examples_prompt = self.load_template("utils/dsl_examples_template.j2")

        # 准备基础文档数据
        self.base_doc = {
            "op_name": self.op_name,
            "task_desc": self.task_desc,
            "framework": self.framework,
            "dsl": self.dsl,
            "func_name": self.func_name,
            "format_instructions": self.format_instructions,

            "api_docs": self.load_doc("api/api.md"),
            "dsl_basic_docs": self.load_doc("basic_docs.md"),
            "dsl_examples": self._load_dsl_examples(),
            "expert_suggestion": self.load_doc("suggestion_docs.md"),

            # 可选参数
            "hardware_docs": get_hardware_doc(self.backend, self.arch),
            "arch_name": self.arch,
            "database_examples": "",
        }

    def load_doc(self, doc_path: str) -> str:
        """
        重写load_doc方法，特殊处理swft后端
        逻辑：
        1. 常规后端：使用标准的文档读取方式
        2. swft后端：
           - 如果指定的文档路径存在，就读取该文档
           - 如果指定的文档路径不存在，则默认使用swft的本地文档

        Args:
            doc_path (str): 文档文件的相对路径

        Returns:
            str: 文档内容
        """
        # 检查是否是swft后端
        if self.dsl.lower() == "swft":
            logger.info(f"检测到swft后端，尝试读取文档: {doc_path}")

            try:
                # 首先尝试使用父类的标准方法读取指定文档
                standard_content = super().load_doc(doc_path)
                if standard_content:
                    logger.info(f"成功读取到swft的指定文档: {doc_path}")
                    return standard_content
                else:
                    logger.info(f"swft指定文档为空，使用默认的swft本地文档")
                    return get_swft_docs_content()

            except Exception as e:
                logger.warning(f"读取swft指定文档失败: {str(e)}，使用默认的swft本地文档")
                return get_swft_docs_content()
        else:
            # 对于其他后端，使用父类的标准方法
            return super().load_doc(doc_path)

    def _load_dsl_examples(self) -> str:
        """加载DSL示例代码（返回所有示例）"""
        import os
        from pathlib import Path

        try:
            # 获取examples目录路径
            project_root = get_project_root()
            examples_dir = Path(project_root) / "resources" / "docs" / "air_docs_0812" / "examples"

            if not examples_dir.exists():
                logger.warning(f"Air examples directory not found: {examples_dir}")
                return ""

            # 收集所有.air文件内容
            example_codes = []
            air_files = sorted(examples_dir.glob("*.air"))

            for air_file in air_files:
                try:
                    content = air_file.read_text(encoding='utf-8')
                    # 从文件名提取操作类型
                    op_type = air_file.stem.split('_')[1]  # 例如：TestAddOperator_add_8x2048_f16 -> add
                    example_codes.append(f"# Example: {op_type} operation ({air_file.name})\n{content}")
                except Exception as e:
                    logger.warning(f"Failed to read air example file {air_file}: {e}")

            if example_codes:
                return "\n\n".join(example_codes)
            else:
                logger.warning("No air example files found")
                return ""

        except Exception as e:
            logger.error(f"Error loading DSL examples: {e}")
            return ""

    def _get_example_files(self) -> list:
        """获取所有示例文件名列表"""
        import os
        from pathlib import Path

        try:
            project_root = get_project_root()
            examples_dir = Path(project_root) / "resources" / "docs" / "air_docs_0812" / "examples"

            if not examples_dir.exists():
                logger.warning(f"Air examples directory not found: {examples_dir}")
                return []

            air_files = sorted(examples_dir.glob("*.air"))
            return [air_file.name for air_file in air_files]

        except Exception as e:
            logger.error(f"Error getting example files: {e}")
            return []

    async def _select_relevant_examples(self, op_name: str, task_desc: str) -> str:
        """使用LLM选择相关的示例文件"""
        import os
        from pathlib import Path
        from langchain.prompts import PromptTemplate

        try:
            # 获取所有示例文件名
            example_files = self._get_example_files()
            if not example_files:
                return ""

            # 创建prompt模板
            example_selection_template = PromptTemplate(
                input_variables=["op_name", "task_desc", "file_list"],
                template="""你是一个AI助手，需要为给定的算子选择最相关的示例代码。

任务信息：
- 算子名称：{op_name}
- 任务描述：{task_desc}

可用的示例文件（文件名列表）：
{file_list}

请从上述文件中选择2个最相关的示例文件。选择标准：
1. 算子类型的相关性（例如池化算子参考其他池化算子）
2. 数据类型的相似性（f16/f32）
3. 操作复杂度的相似性

请直接返回选中的文件名，每行一个文件名，不要有其他说明。
如果没有相关的，返回最通用的1个示例。
"""
            )

            # 准备输入数据
            input_data = {
                "op_name": op_name,
                "task_desc": task_desc,
                "file_list": chr(10).join(f'- {fname}' for fname in example_files)
            }

            # 使用run_llm调用LLM
            model_name = self.model_config.get("example_selector", self.model_config.get("coder", "ollama_qwen_coder_7b_default"))
            response_content, _, _ = await self.run_llm(example_selection_template, input_data, model_name)

            # 解析响应
            selected_files = [line.strip() for line in response_content.strip().split('\n') if line.strip()]

            # 限制为最多2个文件
            selected_files = selected_files[:2]

            # 记录选择的文件
            logger.info(f"[Example Selection] Op: {op_name}")
            logger.info(f"[Example Selection] Selected {len(selected_files)} files: {selected_files}")

            # 加载选中的示例内容
            project_root = get_project_root()
            examples_dir = Path(project_root) / "resources" / "docs" / "air_docs_0812" / "examples"

            example_codes = []
            for fname in selected_files:
                file_path = examples_dir / fname
                if file_path.exists():
                    try:
                        content = file_path.read_text(encoding='utf-8')
                        op_type = fname.split('_')[1] if '_' in fname else 'unknown'
                        example_codes.append(f"# Example: {op_type} operation ({fname})\n{content}")
                    except Exception as e:
                        logger.warning(f"Failed to read selected example file {fname}: {e}")

            return "\n\n".join(example_codes) if example_codes else ""

        except Exception as e:
            logger.error(f"Error selecting relevant examples: {e}")
            # 降级处理：返回所有示例
            return self._load_dsl_examples()

    async def run(self, task_info: dict) -> Tuple[str, str, str]:
        """执行代码生成

        Args:
            task_info: 任务信息字典，包含当前所有代码和状态

        Returns:
            Tuple[str, str, str]: 生成的代码、提示信息和推理过程
        """
        try:
            # 从task_info中获取代码信息
            sketch = task_info.get('designer_code', '')

            # 从task_info中获取conductor的建议
            conductor_suggestion = task_info.get('conductor_suggestion', '')

            # 获取api文档
            if False:
                api_parser = ParserFactory.get_api_parser()
                format_api_instructions = api_parser.get_format_instructions()
                api_input_data = {
                    **self.base_doc,
                    "sketch": sketch,  # AUL代码作为sketch
                    "llm_suggestions": conductor_suggestion,  # Conductor建议
                    "error_log": task_info.get('verifier_error', ''),
                    "format_instructions": format_api_instructions
                }

                self.api_step_count += 1
                to_update_api_details = {
                    "agent_name": "api",
                    "hash": task_info.get("task_id", "Api"),
                    "task_id": task_info.get("task_id", ""),
                    "step": self.api_step_count,
                }
                self.context.update(to_update_api_details)

                api_docs_json, _, _ = await self.run_llm(self.api_docs_prompt, api_input_data, self.model_config.get("api_generator", "default"))
                parsed_content = api_parser.parse(api_docs_json)
                api_docs_suitable = "\n\n".join(
                    f"API name: {name}\nAPI description:{desc}\nAPI implement：\n{impl}"
                    for name, desc, impl in zip(
                        parsed_content.api_name,
                        parsed_content.api_desc,
                        parsed_content.api_example
                    )
                )
            else:
                api_docs_suitable = self.base_doc["api_docs"]

            # 获取dsl示例代码 - 使用LLM选择相关示例
            if os.environ['AIKG_USE_MOCK'] == '1':
                dsl_examples_suitable = ''
            else:
                dsl_examples_suitable = await self._select_relevant_examples(self.op_name, self.task_desc)

            # 用于测试的早期退出机制
            if os.environ.get('AIKG_TEST_EXAMPLE_SELECTION', '0') == '1':
                logger.info(f"[TEST MODE] Selected examples for op '{self.op_name}':")
                logger.info(f"[TEST MODE] Task description: {self.task_desc}")
                logger.info(f"[TEST MODE] Selected examples content preview (first 500 chars):")
                logger.info(dsl_examples_suitable[:500] if dsl_examples_suitable else "[No examples selected]")
                # 返回一个测试用的简单代码以满足返回值要求
                return ("# Test mode - example selection completed", "", "")

            # 基于base_doc构建输入，只更新变化的部分
            input_data = {
                **self.base_doc,
                "sketch": sketch,  # AUL代码作为sketch
                "llm_suggestions": conductor_suggestion,  # Conductor建议
                "error_log": task_info.get('verifier_error', ''),
                "inspirations": get_inspirations(task_info.get('inspirations', [])),
                "api_docs_suitable": api_docs_suitable,
                "dsl_examples_suitable": dsl_examples_suitable,
            }

            # 执行LLM生成前更新context，确保正确性
            self.codegen_step_count += 1
            to_update_codegen_details = {
                "agent_name": "coder",
                "hash": task_info.get("task_id", "Coder"),
                "task_id": task_info.get("task_id", ""),
                "step": self.codegen_step_count,
            }
            self.context.update(to_update_codegen_details)

            # 执行LLM生成
            return await self.run_llm(self.coder_prompt, input_data, self.model_config["coder"])
        except Exception as e:
            logger.error(f"Exception in coder.run: {type(e).__name__}: {e}")
            raise
