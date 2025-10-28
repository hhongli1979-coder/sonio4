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

import re
import os
from pathlib import Path

"""
从markdown文件中提取triton meta prompts的脚本
"""
def extract_suggestions_from_markdown(dsl_type: str = "triton") -> list[str]:
    """
    从markdown文件中提取suggestion内容
    
    Args:
        dsl_type: DSL类型，默认为"triton"
        
    Returns:
        提取的suggestion列表
    """
    suggestions = []
    
    # 获取markdown文件路径 - 从utils目录回到对应的docs目录
    current_dir = Path(__file__).parent
    # 从utils目录回到resources/docs/{dsl_type}_docs目录
    md_path = current_dir.parent / "resources" / "docs" / f"{dsl_type}_docs" / "meta_prompts.md"
    
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown文件不存在: {md_path}")
    
    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 使用正则表达式匹配## Suggestion X 后面的内容
    pattern = r'## Suggestion \d+\n(.*?)(?=\n## Suggestion \d+|\Z)'
    matches = re.findall(pattern, content, re.DOTALL)
    
    for match in matches:
        # 清理内容，去除首尾空白
        suggestion = match.strip()
        if suggestion:
            suggestions.append(suggestion)
    
    return suggestions


def get_meta_prompts(dsl_type: str) -> list[str]:
    """
    根据DSL类型获取对应的meta prompts
    
    Args:
        dsl_type: DSL类型，如"triton", "swft"等
        
    Returns:
        对应的meta prompts列表
    """
    return extract_suggestions_from_markdown(dsl_type)


# 提取suggestions并存储到triton_meta_prompts
triton_meta_prompts = extract_suggestions_from_markdown("triton")
