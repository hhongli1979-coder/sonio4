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
手写优化建议和实现加载工具
"""

import os
import logging
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple
from ai_kernel_generator import get_project_root

logger = logging.getLogger(__name__)


class HandwriteLoader:
    """手写优化建议和实现加载器"""
    
    def __init__(self, dsl: str = "triton"):
        """初始化加载器
        
        Args:
            dsl: DSL类型，默认为"triton"
        """
        self.dsl = dsl
        self.project_root = Path(get_project_root())
        
        # 手写文件路径
        self.handwrite_base_dir = self.project_root / "resources" / "docs" / f"{dsl}_docs" / "hand_write"
        self.improvements_dir = self.handwrite_base_dir / "improvements"
        self.triton_docs_dir = self.handwrite_base_dir / f"{dsl}_docs"
        
        # benchmark任务路径
        self.benchmark_dir = self.project_root.parent / "benchmark" / "aikgbench" / "static_shape"
        
        # 缓存所有可用的数据对
        self._data_pairs = []
        self._load_data_pairs()
        
    def _load_data_pairs(self) -> None:
        """加载所有可用的数据对（torch文件，triton文件，优化建议文件）"""
        if not self.improvements_dir.exists() or not self.triton_docs_dir.exists():
            logger.warning(f"Hand write directories not found: {self.handwrite_base_dir}")
            return
        
        # 遍历improvements目录下的所有.md文件
        for improvement_file in self.improvements_dir.glob("*.md"):
            file_stem = improvement_file.stem  # 文件名（不含扩展名）
            
            # 查找对应的triton实现文件
            triton_file = self.triton_docs_dir / f"{file_stem}.py"
            if not triton_file.exists():
                logger.debug(f"Triton implementation not found for {file_stem}, skipping")
                continue
            
            # 查找对应的torch任务文件（在benchmark目录下递归查找）
            torch_file = self._find_torch_file(file_stem)
            if not torch_file:
                logger.debug(f"Torch task file not found for {file_stem}, skipping")
                continue
            
            # 添加数据对
            data_pair = {
                'name': file_stem,
                'torch_file': torch_file,
                'triton_file': triton_file,
                'improvement_file': improvement_file
            }
            self._data_pairs.append(data_pair)
            logger.debug(f"Loaded data pair: {file_stem}")
        
        logger.debug(f"Loaded {len(self._data_pairs)} hand-write data pairs")
    
    def _find_torch_file(self, file_stem: str) -> Path:
        """在benchmark目录下递归查找对应的torch文件
        
        Args:
            file_stem: 文件名（不含扩展名）
            
        Returns:
            Path: torch文件路径，如果未找到返回None
        """
        if not self.benchmark_dir.exists():
            return None
        
        # 递归查找匹配的.py文件
        for torch_file in self.benchmark_dir.rglob(f"{file_stem}.py"):
            return torch_file
        
        return None
    
    def get_all_pairs(self) -> List[Dict[str, Any]]:
        """获取所有数据对
        
        Returns:
            List[Dict]: 数据对列表
        """
        return self._data_pairs.copy()
    
    def get_pair_count(self) -> int:
        """获取数据对数量
        
        Returns:
            int: 数据对数量
        """
        return len(self._data_pairs)
    
    def read_pair_content(self, data_pair: Dict[str, Any]) -> Tuple[str, str, str]:
        """读取数据对的内容
        
        Args:
            data_pair: 数据对字典
            
        Returns:
            Tuple[str, str, str]: (torch代码, triton代码, 优化建议)
        """
        try:
            # 读取torch文件
            with open(data_pair['torch_file'], 'r', encoding='utf-8') as f:
                torch_content = f.read().strip()
            
            # 读取triton文件
            with open(data_pair['triton_file'], 'r', encoding='utf-8') as f:
                triton_content = f.read().strip()
            
            # 读取优化建议文件
            with open(data_pair['improvement_file'], 'r', encoding='utf-8') as f:
                improvement_content = f.read().strip()
            
            return torch_content, triton_content, improvement_content
        
        except Exception as e:
            logger.error(f"Failed to read pair content for {data_pair['name']}: {e}")
            return "", "", ""


class HandwriteSampler:
    """手写建议采样器，用于在evolve过程中管理建议的传入"""
    
    def __init__(self, dsl: str = "triton", sample_num: int = 2):
        """初始化采样器
        
        Args:
            dsl: DSL类型
            sample_num: 每次采样的数量
        """
        self.loader = HandwriteLoader(dsl)
        self.sample_num = sample_num
        
        # 维护已使用的建议索引列表（用于避免重复）
        self._used_indices = []
        
        # 获取所有可用的数据对
        self._all_pairs = self.loader.get_all_pairs()
        self._total_count = len(self._all_pairs)
        
        if self._total_count == 0:
            logger.warning("No hand-write data pairs available")
        else:
            logger.debug(f"HandwriteSampler initialized with {self._total_count} data pairs")
    
    def sample(self) -> List[Dict[str, str]]:
        """采样指定数量的建议
        
        策略：
        1. 优先保证不重复，从未使用过的建议中随机选择
        2. 当所有建议都使用过后，重置已使用列表，重新开始
        
        Returns:
            List[Dict]: 采样的建议列表，每个元素包含：
                - name: 建议名称
                - torch_code: torch代码
                - triton_code: triton代码
                - improvement: 优化建议
        """
        if self._total_count == 0:
            return []
        
        # 如果所有建议都用完了，重置已使用列表
        if len(self._used_indices) >= self._total_count:
            logger.debug("All hand-write suggestions used, resetting used list")
            self._used_indices = []
        
        # 获取未使用的索引
        available_indices = [i for i in range(self._total_count) if i not in self._used_indices]
        
        # 确定本次采样数量
        actual_sample_num = min(self.sample_num, len(available_indices))
        
        # 随机选择
        selected_indices = random.sample(available_indices, actual_sample_num)
        
        # 标记为已使用
        self._used_indices.extend(selected_indices)
        
        # 读取并返回选中的建议
        sampled_suggestions = []
        for idx in selected_indices:
            data_pair = self._all_pairs[idx]
            torch_code, triton_code, improvement = self.loader.read_pair_content(data_pair)
            
            if torch_code and triton_code and improvement:
                sampled_suggestions.append({
                    'name': data_pair['name'],
                    'torch_code': torch_code,
                    'triton_code': triton_code,
                    'improvement': improvement
                })
                logger.debug(f"Sampled hand-write suggestion: {data_pair['name']}")
        
        logger.debug(f"Sampled {len(sampled_suggestions)} hand-write suggestions, "
                    f"{len(self._used_indices)}/{self._total_count} used")
        
        return sampled_suggestions
    
    def reset(self) -> None:
        """重置已使用列表"""
        self._used_indices = []
        logger.debug("HandwriteSampler reset")

