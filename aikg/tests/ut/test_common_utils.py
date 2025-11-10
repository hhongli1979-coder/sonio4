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
import tempfile
import os
import yaml
from pathlib import Path
from ai_kernel_generator.utils.common_utils import load_yaml, create_log_dir, remove_copyright_from_text, get_md5_hash


class TestCommonUtils:
    """测试通用工具函数"""

    def test_load_yaml_success(self, tmp_path):
        """测试成功加载YAML文件"""
        # 创建一个临时YAML文件
        yaml_content = """
key1: value1
key2:
  nested_key: nested_value
list_key:
  - item1
  - item2
"""
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text(yaml_content)
        
        config = load_yaml(str(yaml_file))
        assert config["key1"] == "value1"
        assert config["key2"]["nested_key"] == "nested_value"
        assert config["list_key"] == ["item1", "item2"]

    def test_load_yaml_file_not_found(self):
        """测试加载不存在的YAML文件"""
        with pytest.raises(FileNotFoundError):
            load_yaml("/nonexistent/path/to/file.yaml")

    def test_load_yaml_invalid_yaml(self, tmp_path):
        """测试加载无效YAML内容"""
        # 创建一个包含无效YAML的文件
        invalid_yaml_content = """
key1: value1
  invalid_indent: value2
"""
        yaml_file = tmp_path / "invalid.yaml"
        yaml_file.write_text(invalid_yaml_content)
        
        with pytest.raises(Exception):  # yaml.safe_load会抛出具体的YAML错误
            load_yaml(str(yaml_file))

    def test_create_log_dir(self):
        """测试创建日志目录"""
        log_dir = create_log_dir("test_prefix")
        
        # 检查目录是否存在
        assert os.path.exists(log_dir)
        assert os.path.isdir(log_dir)
        
        # 检查目录名是否包含前缀
        assert "test_prefix" in os.path.basename(log_dir)
        
        # 清理测试目录
        os.rmdir(log_dir)

    def test_remove_copyright_from_text_empty(self):
        """测试清除空文本中的版权信息"""
        assert remove_copyright_from_text("") == ""
        assert remove_copyright_from_text(None) is None

    def test_remove_copyright_from_text_no_copyright(self):
        """测试清除不包含版权信息的文本"""
        text = "This is a test text without copyright."
        assert remove_copyright_from_text(text) == text

    def test_remove_copyright_from_text_with_copyright(self):
        """测试清除包含版权信息的文本"""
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