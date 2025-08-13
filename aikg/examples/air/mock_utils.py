"""Mock工具模块"""
import os
import asyncio
from unittest.mock import AsyncMock, MagicMock

# Mock响应模板
MOCK_CONDUCTOR_RESPONSE = '''
```json
{
    "decision": "verifier",
    "analysis": "Air代码生成完成，需要验证",
    "suggestion": "请验证生成的Air kernel"
}
```
'''

# 默认的Mock Air代码 - ReLU实现
# Mock文件必须使用外部的mock.air文件，不支持默认代码


def load_mock_air_code(file_path):
    """加载Mock Air代码
    
    Args:
        file_path: Air代码文件路径，必须提供
    
    Returns:
        str: 格式化的Mock响应
    """
    if not file_path:
        raise ValueError("必须提供Air代码文件路径")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Mock Air文件不存在: {file_path}")
    
    with open(file_path, 'r') as f:
        code = f.read()
    
    # 转义代码中的特殊字符
    code = code.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')
    
    return f'''
```json
{{
    "code": "{code}"
}}
```
'''


async def mock_run_llm(self, prompt, input_data, model_config):
    """Mock run_llm方法
    
    模拟LLM调用，返回预定义的响应
    """
    await asyncio.sleep(0.5)  # 模拟LLM延迟
    
    # 根据agent类型返回不同的响应
    if "Coder" in self.agent_name and "air" in self.agent_name:
        # 根据任务名选择不同的 mock 文件来测试不同的错误类型
        op_name = getattr(self, 'op_name', '')
        
        # 根据任务索引选择不同的错误类型
        if '19' in op_name or 'relu' in op_name.lower():
            mock_file = 'mock_syntax_error.air'
        elif '23' in op_name or 'softmax' in op_name.lower():
            mock_file = 'mock_undefined.air'
        elif '27' in op_name or 'selu' in op_name.lower():
            mock_file = 'mock_type_error.air'
        else:
            mock_file = 'mock.air'  # 默认文件
        
        # 如果文件不存在，使用默认文件
        if not os.path.exists(mock_file):
            mock_file = 'mock.air'
            
        mock_response = load_mock_air_code(mock_file)
        print(f"[Mock] Using {mock_file} for {op_name}")
        return mock_response, "mock_response", "mock_model"
    elif "Conductor" in self.agent_name:
        return MOCK_CONDUCTOR_RESPONSE, "mock_response", "mock_model"
    else:
        # 其他agent也使用mock.air文件
        return load_mock_air_code('mock.air'), "mock_response", "mock_model"


def mock_create_model(name=None, config_path=None):
    """Mock create_model函数
    
    创建一个Mock的模型对象
    """
    mock_model = MagicMock()
    
    # 设置Mock响应，使用固定的mock.air文件
    mock_file = 'mock.air'
    mock_air_code = load_mock_air_code(mock_file)
    
    mock_model.ainvoke = AsyncMock(
        return_value=MagicMock(content=mock_air_code)
    )
    
    return mock_model


def setup_mock_patches():
    """设置Mock补丁
    
    Returns:
        list: patch对象列表，用于with语句
    """
    from unittest.mock import patch
    
    patches = [
        patch('ai_kernel_generator.core.llm.model_loader.create_model', 
              side_effect=mock_create_model),
        patch('ai_kernel_generator.core.agent.agent_base.AgentBase.run_llm', 
              mock_run_llm)
    ]
    
    return patches