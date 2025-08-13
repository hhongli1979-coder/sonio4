#!/usr/bin/env python3
"""Prompt 预生成工具 - 在任务执行前生成 LLM 的输入文件"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

# 添加 AIKG 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
aikg_path = os.path.abspath(os.path.join(current_dir, '../../python'))
sys.path.insert(0, aikg_path)

from ai_kernel_generator import get_project_root
from ai_kernel_generator.config.config_validator import load_config


def generate_coder_prompt(task_name: str, task_desc: str, dsl: str, output_dir: str) -> str:
    """生成 coder agent 的 prompt 并保存到文件
    
    Args:
        task_name: 任务名称
        task_desc: 任务描述
        dsl: DSL 类型 (air/triton)
        output_dir: 输出目录
        
    Returns:
        str: 生成的 prompt 文件路径
    """
    from ai_kernel_generator.core.agent.coder import Coder
    
    # 创建一个临时的 Coder 实例来获取模板和文档
    # 这里使用默认的配置，因为我们只需要模板和文档
    config = load_config(dsl)
    
    # 获取 workflow 配置路径 - 使用 get_project_root() 函数
    # get_project_root() 返回的是 ai_kernel_generator 包的目录
    ai_kernel_generator_root = get_project_root()
    workflow_config_path = os.path.join(ai_kernel_generator_root, "config", "coder_only_workflow.yaml")
    
    # 创建 Coder 实例（使用默认参数）
    coder = Coder(
        op_name=task_name,
        task_desc=task_desc,
        dsl=dsl,
        backend="cpu",  # 使用 CPU backend 避免硬件文档问题
        arch="",  # CPU 不需要指定架构
        config=config,
        framework="numpy",  # 默认框架
        workflow_config_path=workflow_config_path
    )
    
    # 准备输入数据（初始运行时的状态）
    input_data = {
        **coder.base_doc,  # 包含所有基础文档
        "sketch": "",  # 初始时没有 sketch
        "llm_suggestions": "",  # 初始时没有建议
        "error_log": "",  # 初始时没有错误
        "inspirations": "",  # 初始时没有灵感
        "api_docs_suitable": coder.base_doc["api_docs"],  # 使用完整的 API 文档
        "dsl_examples_suitable": coder.base_doc["dsl_examples"],  # 使用完整的示例
    }
    
    # 格式化 prompt
    formatted_prompt = coder.coder_prompt.format(**input_data)
    
    # 保存 prompt 到文件
    os.makedirs(output_dir, exist_ok=True)
    prompt_file = os.path.join(output_dir, f"{task_name}_coder_prompt.txt")
    
    with open(prompt_file, 'w', encoding='utf-8') as f:
        f.write(formatted_prompt)
    
    # 同时保存输入数据的摘要，方便调试
    summary_file = os.path.join(output_dir, f"{task_name}_input_summary.json")
    summary_data = {
        "task_name": task_name,
        "task_desc": task_desc,
        "dsl": dsl,
        "prompt_length": len(formatted_prompt),
        "api_docs_length": len(input_data["api_docs"]),
        "dsl_examples_count": input_data["dsl_examples"].count("def "),
        "generated_at": datetime.now().isoformat()
    }
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    
    print(f"   - Input summary: {summary_file}")
    
    return prompt_file


def prepare_task_prompts(config_file: str) -> dict:
    """准备任务的所有 prompts
    
    Args:
        config_file: 任务配置文件路径
        
    Returns:
        dict: 包含各种 prompt 文件路径的字典
    """
    # 加载任务配置
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    # 创建 prompt 输出目录
    base_dir = os.path.dirname(config_file)
    prompt_dir = os.path.join(base_dir, "prompts")
    os.makedirs(prompt_dir, exist_ok=True)
    
    # 生成 coder prompt
    coder_prompt_file = generate_coder_prompt(
        task_name=config['task_name'],
        task_desc=config['task_desc'],
        dsl=config['dsl'],
        output_dir=prompt_dir
    )
    
    result = {
        'coder_prompt': coder_prompt_file,
        'generated_at': datetime.now().isoformat()
    }
    
    # 保存结果摘要
    summary_file = os.path.join(prompt_dir, "prompt_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"✅ Prompts 生成完成:")
    print(f"   - Coder prompt: {coder_prompt_file}")
    print(f"   - Summary: {summary_file}")
    
    return result


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='预生成任务的 LLM prompts')
    parser.add_argument('--config', type=str, required=True,
                       help='任务配置文件路径')
    parser.add_argument('--task-name', type=str,
                       help='任务名称（如果不提供配置文件）')
    parser.add_argument('--task-desc', type=str,
                       help='任务描述（如果不提供配置文件）')
    parser.add_argument('--dsl', type=str, default='air',
                       help='DSL 类型: air 或 triton')
    parser.add_argument('--output-dir', type=str, default='./prompts',
                       help='输出目录')
    
    args = parser.parse_args()
    
    if args.config:
        # 使用配置文件
        prepare_task_prompts(args.config)
    elif args.task_name and args.task_desc:
        # 直接生成单个 prompt
        prompt_file = generate_coder_prompt(
            task_name=args.task_name,
            task_desc=args.task_desc,
            dsl=args.dsl,
            output_dir=args.output_dir
        )
        print(f"✅ Coder prompt 生成完成: {prompt_file}")
    else:
        print("❌ 请提供 --config 或 --task-name 和 --task-desc")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())