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
进化算法工具函数集合
"""

import os
import json
import random
import uuid
import logging
from typing import List, Dict, Any, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


def generate_unique_id() -> str:
    """生成唯一ID
    
    Returns:
        str: 唯一ID字符串
    """
    return str(uuid.uuid4())


def pretty_print_results(results: List[Tuple[str, bool]]):
    """打印进化结果

    Args:
        results: 任务执行结果列表
    """
    logger.info("=" * 60)
    logger.info("EVOLVE ROUND RESULTS")
    logger.info("=" * 60)

    success_count = 0
    total_count = len(results)

    for op_name, success in results:
        status = "✓ SUCCESS" if success else "✗ FAILED"
        logger.info(f"{op_name}: {status}")
        if success:
            success_count += 1

    success_rate = success_count / total_count if total_count > 0 else 0
    logger.info("-" * 60)
    logger.info(f"Success Rate: {success_count}/{total_count} ({success_rate:.2%})")
    logger.info("=" * 60)


def load_meta_prompts(parallel_num: int) -> list[str]:
    """
    返回长度为 parallel_num 的 meta prompt 列表。
    
    Args:
        parallel_num: 并行任务数

    Returns:
        list[str]: meta prompts 字符串列表
        ▪ 当parallel_num <= n时：随机不重复选择

        ▪ 当parallel_num > n时：随机重复选择，保证parallel_num条数据

    """
    try:
        from ai_kernel_generator.resources.docs.triton_docs.meta_prompts import (
            triton_meta_prompts,
        )

        assert triton_meta_prompts
        assert isinstance(
            triton_meta_prompts, list
        ), "triton_meta_prompts should be a list"

        n = len(triton_meta_prompts)
        
        if parallel_num <= n:
            # 随机不重复选择parallel_num个
            return random.sample(triton_meta_prompts, parallel_num)
        else:
            # 需要重复选择，保证parallel_num条数据
            result = []
            while len(result) < parallel_num:
                # 每轮随机打乱所有prompts
                shuffled_prompts = triton_meta_prompts.copy()
                random.shuffle(shuffled_prompts)
                
                # 取需要的数量
                remaining = parallel_num - len(result)
                result.extend(shuffled_prompts[:min(remaining, n)])
            
            return result
            
    except Exception as e:
        logger.error(f"Failed to load meta prompts: {e}")
        return [""] * parallel_num


def save_implementation(impl_data: Dict[str, Any], storage_dir: str) -> None:
    """保存实现到本地文件

    Args:
        impl_data: 实现数据字典
        storage_dir: 存储目录
    """
    try:
        os.makedirs(storage_dir, exist_ok=True)

        # 确保有唯一ID
        if 'id' not in impl_data:
            impl_data['id'] = generate_unique_id()

        # 生成唯一文件名
        round_idx = impl_data.get('round', 0)
        task_id = impl_data.get('task_id', 'unknown')
        impl_id = impl_data.get('id', 'unknown')[:8]  # 取ID前8位作为文件名的一部分
        filename = f"impl_{round_idx}_{task_id}_{impl_id}.json"
        filepath = os.path.join(storage_dir, filename)

        # 保存数据
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(impl_data, f, ensure_ascii=False, indent=2)

        logger.debug(f"Saved implementation to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save implementation: {e}")


def load_best_implementations(storage_dir: str, max_count: int = 5) -> List[Dict[str, Any]]:
    """从本地文件加载最佳实现

    Args:
        storage_dir: 存储目录
        max_count: 最大加载数量

    Returns:
        按性能排序的最佳实现列表
    """
    implementations = []

    try:
        if not os.path.exists(storage_dir):
            return implementations

        for filename in os.listdir(storage_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(storage_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        impl_data = json.load(f)
                        # 确保每个实现都有唯一ID
                        if 'id' not in impl_data:
                            impl_data['id'] = generate_unique_id()
                        implementations.append(impl_data)
                except Exception as e:
                    logger.warning(f"Failed to load {filepath}: {e}")

        # 按性能排序（gen_time越小越好）
        implementations.sort(key=lambda x: x.get('profile', (float('inf'), 0.0, 0.0))[0])

        logger.info(f"Loaded {len(implementations)} implementations from {storage_dir}")
        return implementations[:max_count]

    except Exception as e:
        logger.error(f"Failed to load implementations from {storage_dir}: {e}")
        return implementations


def classify_implementations_by_performance(implementations: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """按性能将实现分为三层：差、中等、好

    Args:
        implementations: 实现列表（已按性能排序，gen_time越小越好）

    Returns:
        分层后的实现字典，包含'good', 'medium', 'poor'三个层级
    """
    if not implementations:
        return {'good': [], 'medium': [], 'poor': []}

    # 过滤出有效的加速比数据
    valid_impls = []
    for impl in implementations:
        profile = impl.get('profile', (float('inf'), 0.0, 0.0))
        if len(profile) >= 3 and profile[2] != float('inf') and profile[2] > 0:
            valid_impls.append(impl)

    if not valid_impls:
        return {'good': [], 'medium': [], 'poor': []}

    total_count = len(valid_impls)

    # 按加速比排序（从高到低）
    valid_impls.sort(key=lambda x: x['profile'][2], reverse=True)

    # 分层策略：前30%为好，中间40%为中等，后30%为差
    good_count = max(1, int(total_count * 0.3))
    medium_count = max(1, int(total_count * 0.4))

    classified = {
        'good': valid_impls[:good_count],
        'medium': valid_impls[good_count:good_count + medium_count],
        'poor': valid_impls[good_count + medium_count:]
    }

    logger.info(f"Performance classification: good={len(classified['good'])}, "
                f"medium={len(classified['medium'])}, poor={len(classified['poor'])}")

    return classified


def sample_inspirations(implementations: List[Dict[str, Any]], sample_num: int = 2, use_all: bool = False, use_tiered_sampling: bool = False, parent_implementations: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """从实现列表中采样inspiration格式的数据

    Args:
        implementations: 实现列表
        sample_num: 采样数量（当use_all=False时生效）
        use_all: 是否使用所有数据，如果True则按性能排序返回所有数据
        use_tiered_sampling: 是否使用分层采样策略
        parent_implementations: 父代实现列表，用于避免重复采样

    Returns:
        inspiration格式的数据列表
    """
    if not implementations:
        return []

    # 收集父代ID，用于排除重复
    parent_ids = set()
    if parent_implementations:
        for parent in parent_implementations:
            parent_id = parent.get('id')
            if parent_id:
                parent_ids.add(parent_id)

    # 排除父代实现
    filtered_implementations = []
    for impl in implementations:
        impl_id = impl.get('id')
        if impl_id and impl_id not in parent_ids:
            filtered_implementations.append(impl)
        elif not impl_id and impl not in parent_implementations:
            # 没有ID的实现也添加进去，但排除父代
            filtered_implementations.append(impl)

    implementations = filtered_implementations

    if use_all:
        # 使用所有数据，按性能排序
        selected = implementations  # implementations已经按性能排序
    else:
        # 检查是否有足够数据进行分层采样
        if use_tiered_sampling and len(implementations) >= 3:  # 至少需要3个实现才进行分层
            # 分层采样：从好、中等、差三个层级各选一个
            classified = classify_implementations_by_performance(implementations)

            selected = []
            # 从每个层级选择一个最佳的
            for tier in ['good', 'medium', 'poor']:
                if classified[tier]:
                    selected.append(classified[tier][0])  # 选择该层级最佳的

            # 如果需要更多样本，从最佳层级补充
            while len(selected) < sample_num and classified['good']:
                remaining_good = [impl for impl in classified['good'] if impl not in selected]
                if remaining_good:
                    selected.append(remaining_good[0])
                else:
                    break

            logger.info(f"Tiered sampling selected {len(selected)} inspirations from different performance tiers")
        else:
            # 传统采样策略
            if len(implementations) <= sample_num:
                selected = implementations
            else:
                # 50%概率选择最佳的，50%概率随机选择
                best_count = max(1, sample_num // 2)
                random_count = sample_num - best_count

                selected = implementations[:best_count]  # 最佳的几个
                if random_count > 0 and len(implementations) > best_count:
                    remaining = implementations[best_count:]
                    selected.extend(random.sample(remaining, min(random_count, len(remaining))))

    # 转换为inspiration格式
    inspirations = []
    for impl in selected:
        profile_tuple = impl.get('profile', (float('inf'), 0.0, 0.0))

        # 优先使用sketch，如果没有sketch则使用原始代码
        sketch = impl.get('sketch', '')
        impl_code = impl.get('impl_code', '')

        inspiration = {
            'id': impl.get('id'),  # 保留ID信息
            'sketch': sketch,  # 使用sketch作为inspiration内容
            'impl_code': impl_code,  # 使用原始代码作为inspiration内容
            'profile': profile_tuple,  # 保持完整的三元组
            'strategy_mode': 'evolution'
        }
        inspirations.append(inspiration)

    return inspirations


def migrate_elites(islands: List[List[Dict[str, Any]]], migration_size: int = 1) -> List[List[Dict[str, Any]]]:
    """在岛屿间迁移精英个体
    
    Args:
        islands: 所有岛屿的实现列表
        migration_size: 每个岛屿迁移的个体数
        
    Returns:
        更新后的岛屿列表
    """
    if len(islands) < 2:
        return islands
        
    updated_islands = [island.copy() for island in islands]
    
    # 收集所有岛屿的精英
    elites = []
    for island in islands:
        # 每个岛屿选择最好的几个个体
        sorted_island = sorted(island, key=lambda x: x.get('profile', (float('inf'), 0.0, 0.0))[0])
        elites.extend(sorted_island[:migration_size])
    
    # 随机打乱精英列表
    random.shuffle(elites)
    
    # 将精英分配给其他岛屿
    for i, island in enumerate(updated_islands):
        # 获取当前岛屿已有的实现ID集合，避免重复
        existing_ids = {impl.get('id') for impl in island if impl.get('id')}
        
        # 从其他岛屿的精英中选择
        other_elites = [elite for j, elite_list in enumerate(islands) 
                       for elite in elite_list[:migration_size] if j != i]
        
        if other_elites:
            # 顺延选择，跳过重复的实现
            selected_elites = []
            for elite in other_elites:
                if len(selected_elites) >= migration_size:
                    break
                elite_id = elite.get('id')
                if elite_id not in existing_ids:
                    selected_elites.append(elite)
                    existing_ids.add(elite_id)
                # 如果有重复，继续检查下一个
            
            # 如果选择的数量不够，继续从剩余的精英中选择
            if len(selected_elites) < migration_size:
                for elite in other_elites:
                    if len(selected_elites) >= migration_size:
                        break
                    if elite not in selected_elites:
                        selected_elites.append(elite)
            
            island.extend(selected_elites)
    
    return updated_islands


def select_parent_from_elite(current_island_idx: int, num_islands: int, elite_pool: List[Dict[str, Any]]) -> int:
    """从精英机制中选择父代所在的岛屿索引
    
    Args:
        current_island_idx: 当前岛屿索引
        num_islands: 总岛屿数量
        elite_pool: 精英池
        
    Returns:
        父代所在的岛屿索引
    """
    if not elite_pool:
        # 如果精英池为空，返回当前岛屿
        return current_island_idx
    
    # 从精英池中随机选择一个精英个体
    selected_elite = random.choice(elite_pool)
    
    # 根据精英个体的来源岛屿决定父代岛屿
    source_island = selected_elite.get('source_island', None)
    if source_island is not None and source_island != current_island_idx and 0 <= source_island < num_islands:
        return source_island
    else:
        # 选择除当前岛屿外的随机岛屿
        other_islands = [i for i in range(num_islands) if i != current_island_idx]
        if other_islands:
            return random.choice(other_islands)
        else:
            return current_island_idx


def format_performance_stats(round_best_speedups: List[float], global_best_speedup_history: List[float], final_best_speedup: float) -> str:
    """格式化性能统计信息
    
    Args:
        round_best_speedups: 每轮最佳加速比列表
        global_best_speedup_history: 截至每轮的全局最佳加速比历史
        final_best_speedup: 最终全局最佳加速比
        
    Returns:
        str: 格式化后的性能统计信息
    """
    if not round_best_speedups:
        return "无性能统计数据"
        
    result = []
    result.append("🚀 加速比统计汇总:")
    result.append(f"  每轮最佳加速比: {[f'{x:.2f}x' for x in round_best_speedups]}")
    result.append(f"  截至每轮全局最佳: {[f'{x:.2f}x' for x in global_best_speedup_history]}")
    result.append(f"  最终全局最佳加速比: {final_best_speedup:.2f}x")
    
    # 计算加速比改进趋势
    if len(round_best_speedups) > 1:
        improvements = []
        for i in range(1, len(round_best_speedups)):
            if round_best_speedups[i] > round_best_speedups[i-1]:
                improvements.append(f"轮次{i+1}")
        if improvements:
            result.append(f"  性能改进轮次: {', '.join(improvements)}")
            
    return "\n".join(result)


def create_default_task_description() -> Tuple[str, str]:
    """创建默认任务描述
    
    Returns:
        Tuple[str, str]: (算子名称, 任务描述)
    """
    op_name = "aikg_relu"
    task_desc = '''
import torch
import torch.nn as nn


class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


batch_size = 16
dim = 16384


def get_inputs():
    x = torch.randn(batch_size, dim)
    return [x]


def get_init_inputs():
    return []  # No special initialization inputs needed
'''
    return op_name, task_desc.strip()


def load_config_from_file(config_path: str) -> Dict[str, Any]:
    """从文件加载配置
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Dict[str, Any]: 配置字典
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            import yaml
            return yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to load config from {config_path}: {e}")
        return {}


def save_result_to_file(result: Dict[str, Any], output_dir: str, filename: str = None) -> str:
    """保存结果到文件
    
    Args:
        result: 结果字典
        output_dir: 输出目录
        filename: 文件名（可选）
        
    Returns:
        str: 保存的文件路径
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        if filename is None:
            from datetime import datetime
            timestamp_str = datetime.now().strftime("%Y%m%d%H%M")
            op_name = result.get('op_name', 'unknown')
            dsl = result.get('implementation_type', 'unknown')
            framework = result.get('framework', 'unknown')
            filename = f"evolve_result_{op_name}_{dsl}_{framework}_{timestamp_str}.json"
            
        filepath = os.path.join(output_dir, filename)
        
        # 创建可序列化的结果副本
        serializable_result = create_serializable_result(result)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(serializable_result, f, indent=2, ensure_ascii=False)
            
        logger.info(f"结果已保存到: {filepath}")
        return filepath
    except Exception as e:
        logger.error(f"Failed to save result to file: {e}")
        return ""


def create_serializable_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """创建可序列化的结果副本
    
    Args:
        result: 原始结果字典
        
    Returns:
        Dict[str, Any]: 可序列化的结果字典
    """
    serializable_result = result.copy()
    
    # 处理best_implementations
    if 'best_implementations' in serializable_result:
        serializable_implementations = []
        for impl in serializable_result['best_implementations']:
            serializable_impl = create_serializable_implementation(impl)
            serializable_implementations.append(serializable_impl)
        serializable_result['best_implementations'] = serializable_implementations

    # 处理round_results中的implementations
    if 'round_results' in serializable_result:
        serializable_rounds = []
        for round_result in serializable_result['round_results']:
            serializable_round = round_result.copy()
            if 'implementations' in serializable_round:
                serializable_impls = []
                for impl in serializable_round['implementations']:
                    serializable_impl = create_serializable_implementation(impl)
                    serializable_impls.append(serializable_impl)
                serializable_round['implementations'] = serializable_impls
            serializable_rounds.append(serializable_round)
        serializable_result['round_results'] = serializable_rounds
        
    return serializable_result


def create_serializable_implementation(impl: Dict[str, Any]) -> Dict[str, Any]:
    """创建可序列化的实现副本
    
    Args:
        impl: 原始实现字典
        
    Returns:
        Dict[str, Any]: 可序列化的实现字典
    """
    serializable_impl = impl.copy()
    
    # 从task_info中提取关键代码信息，然后移除整个task_info字段
    if 'task_info' in serializable_impl:
        task_info = serializable_impl['task_info']
        # 提取关键代码字段
        serializable_impl['designer_code'] = task_info.get('designer_code', '')
        serializable_impl['coder_code'] = task_info.get('coder_code', '')
        serializable_impl['task_desc'] = task_info.get('task_desc', '')
        serializable_impl['verifier_result'] = task_info.get('verifier_result', False)
        serializable_impl['verifier_error'] = task_info.get('verifier_error', '')
        # 移除复杂的task_info对象
        del serializable_impl['task_info']

    # 确保profile三元组可以JSON序列化
    if 'profile' in serializable_impl and isinstance(serializable_impl['profile'], tuple):
        serializable_impl['profile'] = list(serializable_impl['profile'])
        
    return serializable_impl