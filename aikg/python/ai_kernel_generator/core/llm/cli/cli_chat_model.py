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

import subprocess
import json
import logging
from typing import Any, List, Optional, ClassVar, Dict
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.callbacks import CallbackManagerForLLMRun

logger = logging.getLogger(__name__)


class CliChat(BaseChatModel):
    CLI_TYPE_TO_BIN: ClassVar[Dict[str, str]] = {
        "cursor": "cursor-agent",
        "codex": "codex",
        "copilot": "copilot",
        "qwen": "qwen",
    }

    cli_type: str
    model: str = "default"
    temperature: float = 0.6
    max_tokens: int = 8192
    bin_path: Optional[str] = None

    @property
    def _llm_type(self) -> str:
        return f"cli_{self.cli_type}"

    def _messages_to_prompt(self, messages: List[BaseMessage]) -> str:
        prompt_parts = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                prompt_parts.append(f"System: {msg.content}")
            elif isinstance(msg, HumanMessage):
                prompt_parts.append(f"User: {msg.content}")
            elif isinstance(msg, AIMessage):
                prompt_parts.append(f"Assistant: {msg.content}")
        return "\n\n".join(prompt_parts)

    def _build_command(self) -> List[str]:
        bin_path = self.bin_path or self.CLI_TYPE_TO_BIN.get(self.cli_type, self.cli_type)

        if self.cli_type == "cursor":
            return [bin_path, "--output-format", "json", "--model", self.model]
        elif self.cli_type == "codex":
            return [bin_path, "exec", "--json", "--model", self.model,
                    "--skip-git-repo-check", "--sandbox", "read-only"]
        elif self.cli_type == "copilot":
            return [bin_path, "--model", self.model, "--allow-all-tools"]
        elif self.cli_type == "qwen":
            return [bin_path, "-m", self.model, "--approval-mode", "yolo", "-o", "json"]
        else:
            raise ValueError(f"不支持的cli_type: {self.cli_type}")

    def _parse_output(self, output: str) -> str:
        if self.cli_type == "cursor":
            response_data = json.loads(output)
            if response_data.get("is_error"):
                raise RuntimeError(f"{self.cli_type} 错误: {response_data.get('result')}")
            return response_data.get("result", "")

        elif self.cli_type == "codex":
            lines = output.strip().split('\n')
            messages = []
            for line in lines:
                if line:
                    try:
                        data = json.loads(line)
                        msg = data.get("item", {})
                        if isinstance(msg, dict) and msg.get("type") == "agent_message":
                            content = msg.get("text", "")
                            if content:
                                messages.append(content)
                    except json.JSONDecodeError:
                        pass
            return "\n".join(messages) if messages else ""

        elif self.cli_type == "copilot":
            lines = output.strip().split('\n')
            message_lines = []
            for line in lines:
                if 'Total usage' in line or 'Total duration' in line or 'Total code' in line or \
                   'Usage by' in line or 'gpt-5' in line or 'claude-' in line.lower():
                    break
                message_lines.append(line)
            return '\n'.join(message_lines).strip()

        elif self.cli_type == "qwen":
            response_data = json.loads(output)
            content = response_data.get("response", "")
            if not content:
                raise RuntimeError(f"{self.cli_type} 未返回有效响应")
            return content

        else:
            return output

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = self._messages_to_prompt(messages)
        cmd = self._build_command()

        try:
            result = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=300
            )

            if result.returncode != 0:
                raise RuntimeError(f"{self.cli_type} 失败: {result.stderr}")

            content = self._parse_output(result.stdout)
            message = AIMessage(content=content)
            generation = ChatGeneration(message=message)

            return ChatResult(generations=[generation])

        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{self.cli_type} 超时")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"无法解析 {self.cli_type} 输出: {e}")

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._generate, messages, stop, run_manager
        )
