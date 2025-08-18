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

import pytest
from unittest.mock import Mock, patch, mock_open
import json
from ai_kernel_generator.utils.common_utils import ParserFactory, remove_copyright_from_text, get_md5_hash


class TestParserFactory:
    """测试解析器工厂"""

    def test_register_parser_success(self):
        """测试成功注册解析器"""
        parser_config = {
            'output_fields': {
                'code': {
                    'field_type': 'str',
                    'mandatory': True,
                    'field_description': 'Generated code'
                }
            }
        }
        
        ParserFactory.register_parser("test_parser", parser_config)
        
        # 验证解析器是否注册成功
        parser = ParserFactory.get_parser("test_parser")
        assert parser is not None
        
        # 清理注册的解析器
        if "test_parser" in ParserFactory._dynamic_parsers:
            del ParserFactory._dynamic_parsers["test_parser"]

    def test_register_parser_invalid_type(self):
        """测试注册包含无效类型的解析器"""
        parser_config = {
            'output_fields': {
                'code': {
                    'field_type': 'invalid_type',
                    'mandatory': True,
                    'field_description': 'Generated code'
                }
            }
        }
        
        ParserFactory.register_parser("test_parser", parser_config)
        
        # 应该会默认为str类型
        parser = ParserFactory.get_parser("test_parser")
        assert parser is not None
        
        # 清理注册的解析器
        if "test_parser" in ParserFactory._dynamic_parsers:
            del ParserFactory._dynamic_parsers["test_parser"]

    def test_get_parser_not_found(self):
        """测试获取不存在的解析器"""
        with pytest.raises(ValueError, match="Parser 'nonexistent_parser' not found"):
            ParserFactory.get_parser("nonexistent_parser")

    def test_list_parsers(self):
        """测试列出所有解析器"""
        # 先注册一个测试解析器
        parser_config = {
            'output_fields': {
                'code': {
                    'field_type': 'str'
                }
            }
        }
        ParserFactory.register_parser("test_parser", parser_config)
        
        parsers = ParserFactory.list_parsers()
        assert "test_parser" in parsers
        
        # 清理注册的解析器
        if "test_parser" in ParserFactory._dynamic_parsers:
            del ParserFactory._dynamic_parsers["test_parser"]

    def test_get_api_parser(self):
        """测试获取API解析器"""
        parser = ParserFactory.get_api_parser()
        assert parser is not None
        assert hasattr(parser, 'pydantic_object')

    def test_get_feature_parser(self):
        """测试获取特征解析器"""
        parser = ParserFactory.get_feature_parser()
        assert parser is not None
        assert hasattr(parser, 'pydantic_object')

    def test_robust_parse_success(self):
        """测试稳健解析成功"""
        parser = ParserFactory.get_feature_parser()
        content = '{"op_name": "test", "op_type": "test_type", "input_specs": "test", "output_specs": "test", "computation": "test", "schedule": "test", "description": "test"}'
        
        result = ParserFactory.robust_parse(content, parser)
        assert result is not None

    def test_robust_parse_with_json_block(self):
        """测试解析包含JSON代码块的内容"""
        parser = ParserFactory.get_feature_parser()
        content = 'Some text before\n```json\n{"op_name": "test", "op_type": "test_type", "input_specs": "test", "output_specs": "test", "computation": "test", "schedule": "test", "description": "test"}\n```\nSome text after'
        
        result = ParserFactory.robust_parse(content, parser)
        assert result is not None

    def test_extract_json_comprehensive_success(self):
        """测试全面提取JSON成功"""
        text = 'Some text\n{"key": "value", "code": "test code"}\nMore text'
        result = ParserFactory._extract_json_comprehensive(text)
        assert result is not None
        assert '"key": "value"' in result

    def test_extract_final_json_success(self):
        """测试提取最终JSON成功"""
        text = 'Some text\n{"key": "value"}'
        result = ParserFactory._extract_final_json(text)
        assert result is not None
        assert '"key": "value"' in result

    def test_extract_function_code_success(self):
        """测试提取函数代码成功"""
        filename = "/test/file.py"
        function_name = "test_function"
        file_content = '''def test_function():
    """Test function"""
    return "test"

def another_function():
    return "another"
'''
        
        with patch('builtins.open', mock_open(read_data=file_content)):
            # 从markdown_utils导入extract_function_code方法
            from ai_kernel_generator.utils.markdown_utils import MarkdownUtils
            code = MarkdownUtils().extract_function_code(filename, function_name)
            assert code is not None
            assert "def test_function():" in code
            assert 'return "test"' in code


class TestTextUtils:
    """测试文本工具函数"""

    def test_remove_copyright_from_text_empty(self):
        """测试从空文本中移除版权信息"""
        assert remove_copyright_from_text("") == ""
        assert remove_copyright_from_text(None) is None

    def test_remove_copyright_from_text_no_copyright(self):
        """测试从不包含版权信息的文本中移除版权信息"""
        text = "This is a test text without copyright."
        assert remove_copyright_from_text(text) == text

    def test_remove_copyright_from_text_with_copyright(self):
        """测试从包含版权信息的文本中移除版权信息"""
        text = """# Copyright 2025 Huawei Technologies Co., Ltd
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

This is the actual content."""
        
        cleaned_text = remove_copyright_from_text(text)
        # 版权信息应该被移除，只保留实际内容
        assert "This is the actual content." in cleaned_text
        assert "Copyright" not in cleaned_text

    def test_get_md5_hash_success(self):
        """测试成功生成MD5哈希"""
        # 测试基本功能
        hash1 = get_md5_hash(a=1, b="test")
        hash2 = get_md5_hash(b="test", a=1)  # 参数顺序不同但值相同，应该得到相同哈希
        
        assert isinstance(hash1, str)
        assert len(hash1) == 32  # MD5哈希长度为32字符
        assert hash1 == hash2  # 相同参数应该得到相同哈希

    def test_get_md5_hash_different_values(self):
        """测试不同值生成不同哈希"""
        hash1 = get_md5_hash(a=1, b="test")
        hash2 = get_md5_hash(a=2, b="test")
        
        assert hash1 != hash2  # 不同参数应该得到不同哈希

    def test_get_md5_hash_no_parameters(self):
        """测试没有参数时抛出异常"""
        with pytest.raises(ValueError, match="至少需要提供一个有效参数"):
            get_md5_hash()

    def test_get_md5_hash_none_values(self):
        """测试忽略None值"""
        hash1 = get_md5_hash(a=1, b=None, c="test")
        hash2 = get_md5_hash(a=1, c="test")
        
        assert hash1 == hash2  # None值应该被忽略