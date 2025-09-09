import pytest
import os
from ai_kernel_generator.core.async_pool.task_pool import TaskPool
from ai_kernel_generator.core.agent.triton_to_aul import TritonToAULConverter
from ai_kernel_generator.config.config_validator import load_config


def find_triton_files(base_path: str) -> list:
    """
    递归查找指定路径下所有triton相关的文件
    
    Args:
        base_path: 基础路径
        
    Returns:
        list: 包含(op_name, file_path)元组的列表
    """
    triton_files = []
    
    if not os.path.exists(base_path):
        print(f"警告: 路径不存在 {base_path}")
        return triton_files
    
    # 遍历所有子目录
    for root, dirs, files in os.walk(base_path):
        for file in files:
            # 匹配以triton相关后缀结尾的文件
            if file.endswith('triton.py'):
                file_path = os.path.join(root, file)
                op_name = file.replace('_triton.py', '')
                triton_files.append((op_name, file_path))
    
    return triton_files


@pytest.mark.asyncio
async def test_convert_triton_to_aul():
    task_pool = TaskPool()
    config = load_config()
    
    # 动态查找所有triton文件
    base_path = "/path-to-your-triton-files"  # 可以根据需要修改路径
    triton_files = find_triton_files(base_path)
    
    if not triton_files:
        print(f"未找到任何triton.py文件在路径: {base_path}")
        return
    
    print(f"找到 {len(triton_files)} 个triton文件")
    
    for i, (op_name, triton_file_path) in enumerate(triton_files):
        
        # 读取triton文件
        try:
            with open(triton_file_path, 'r', encoding='utf-8') as f:
                triton_code = f.read()
        except Exception as e:
            print(f"读取文件失败 {triton_file_path}: {e}")
            continue
        
        # 创建转换器
        converter = TritonToAULConverter(
            op_name=op_name,
            log_dir=config["log_dir"]
        )
        
        # 创建异步任务
        task_pool.create_task(converter.convert_file, triton_code)
    
    results = await task_pool.wait_all()
    