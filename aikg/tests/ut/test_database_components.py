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
from ai_kernel_generator.database.database import Database, RetrievalStrategy
from ai_kernel_generator.database.vector_store import VectorStore
from ai_kernel_generator.database.evolve_database import EvolveDatabase


class TestDatabase:
    """测试数据库类"""

    def test_database_init_default(self):
        """测试数据库默认初始化"""
        with patch('ai_kernel_generator.database.database.DEFAULT_DATABASE_PATH') as mock_default_path:
            mock_default_path.parent.parent.__truediv__.return_value = Mock()
            db = Database()
            assert db is not None

    def test_database_init_custom(self):
        """测试数据库自定义初始化"""
        config_path = "/test/config/path"
        database_path = "/test/database/path"
        
        with patch('pathlib.Path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test_config")):
                db = Database(config_path=config_path, database_path=database_path)
                assert db.database_path == database_path

    def test_database_init_random_mode(self):
        """测试数据库随机模式初始化"""
        with patch('ai_kernel_generator.database.database.DEFAULT_DATABASE_PATH') as mock_default_path:
            mock_default_path.parent.parent.__truediv__.return_value = Mock()
            db = Database(random_mode=True)
            assert db.random_mode is True

    @patch('ai_kernel_generator.database.database.FeatureExtractor')
    def test_extract_features_success(self, mock_feature_extractor):
        """测试成功提取特征"""
        # 模拟特征提取器
        mock_extractor_instance = Mock()
        mock_feature_extractor.return_value = mock_extractor_instance
        
        mock_extractor_instance.run.return_value = ("test_content", "", "")
        
        class MockParsedContent:
            def __init__(self):
                self.op_name = "test_op"
                self.op_type = "test_type"
                self.input_specs = "test_input"
                self.output_specs = "test_output"
                self.computation = "test_computation"
                self.schedule = "test_schedule"
                self.description = "test_description"
        
        mock_extractor_instance.feature_parser.parse.return_value = MockParsedContent()
        
        config = {
            "agent_model_config": {
                "feature_extractor": "deepseek_r1_default"
            }
        }
        
        db = Database(config_path="/test/config", database_path="/test/database")
        db.config = config
        
        features = db.extract_features(
            impl_code="test_impl_code",
            framework_code="test_framework_code",
            backend="cuda",
            arch="a100",
            dsl="triton"
        )
        
        assert features is not None
        assert features["op_name"] == "test_op"

    def test_randomicity_search_success(self):
        """测试随机搜索成功"""
        with patch('pathlib.Path.exists', return_value=True):
            with patch('pathlib.Path.is_dir', return_value=True):
                with patch('pathlib.Path.iterdir') as mock_iterdir:
                    # 模拟目录中的案例
                    mock_case1 = Mock()
                    mock_case1.is_dir.return_value = True
                    mock_case2 = Mock()
                    mock_case2.is_dir.return_value = True
                    mock_iterdir.return_value = [mock_case1, mock_case2]
                    
                    with patch('random.sample') as mock_sample:
                        mock_sample.return_value = [mock_case1]
                        
                        db = Database(database_path="/test/database")
                        result = db.randomicity_search(
                            output_content=["impl_code"],
                            k=1,
                            backend="cuda",
                            arch="a100",
                            dsl="triton",
                            framework="torch"
                        )
                        
                        assert len(result) == 1

    def test_randomicity_search_invalid_params(self):
        """测试随机搜索时无效参数"""
        db = Database(database_path="/test/database")
        
        with pytest.raises(ValueError, match="arch and dsl must be provided"):
            db.randomicity_search(
                output_content=["impl_code"],
                k=1,
                backend="cuda"
                # 缺少arch和dsl
            )

    def test_randomicity_search_path_not_exists(self):
        """测试随机搜索时路径不存在"""
        with patch('pathlib.Path.exists', return_value=False):
            db = Database(database_path="/test/database")
            
            with pytest.raises(ValueError, match="Sample path"):
                db.randomicity_search(
                    output_content=["impl_code"],
                    k=1,
                    backend="cuda",
                    arch="a100",
                    dsl="triton",
                    framework="torch"
                )


class TestVectorStore:
    """测试向量存储类"""

    def test_vector_store_init(self):
        """测试向量存储初始化"""
        with patch('os.environ.__setitem__'):
            with patch('ai_kernel_generator.database.vector_store.FAISS') as mock_faiss:
                mock_faiss.load_local.return_value = Mock()
                
                with patch('pathlib.Path.exists', return_value=True):
                    with patch('pathlib.Path.__truediv__', return_value=Mock()):
                        with patch('ai_kernel_generator.database.vector_store.HuggingFaceEmbeddings'):
                            vector_store = VectorStore("/test/config", "/test/database")
                            assert vector_store is not None

    def test_vector_store_build_empty(self):
        """测试构建空向量存储"""
        with patch('os.environ.__setitem__'):
            with patch('ai_kernel_generator.database.vector_store.HuggingFaceEmbeddings'):
                with patch('pathlib.Path.rglob', return_value=[]):  # 没有元数据文件
                    with patch('ai_kernel_generator.database.vector_store.FAISS') as mock_faiss:
                        vector_store = VectorStore("/test/config", "/test/database")
                        # 应该成功创建空的向量存储
                        assert vector_store is not None


class TestEvolveDatabase:
    """测试进化数据库类"""

    def test_evolve_database_init(self):
        """测试进化数据库初始化"""
        with patch('ai_kernel_generator.database.evolve_database.DEFAULT_EVOLVE_DATABASE_PATH') as mock_default_path:
            mock_default_path.parent.parent.__truediv__.return_value = Mock()
            db = EvolveDatabase()
            assert db is not None
            # 应该使用默认的进化数据库路径
            assert db.database_path is not None

    def test_evolve_database_init_custom(self):
        """测试进化数据库自定义初始化"""
        config_path = "/test/config/path"
        database_path = "/test/database/path"
        
        with patch('pathlib.Path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data="test_config")):
                db = EvolveDatabase(config_path=config_path, database_path=database_path)
                assert db.database_path == database_path

    def test_optimality_search_success(self):
        """测试最优性搜索成功"""
        with patch('pathlib.Path.rglob') as mock_rglob:
            # 模拟元数据文件
            mock_metadata_file = Mock()
            mock_rglob.return_value = [mock_metadata_file]
            
            with patch('builtins.open', mock_open(read_data='{"profile": 1.0}')):
                db = EvolveDatabase(database_path="/test/database")
                result = db.optimality_search()
                
                # 应该返回一个包含文档的列表
                assert isinstance(result, list)

    def test_optimality_search_invalid_json(self):
        """测试最优性搜索时无效JSON"""
        with patch('pathlib.Path.rglob') as mock_rglob:
            # 模拟元数据文件
            mock_metadata_file = Mock()
            mock_rglob.return_value = [mock_metadata_file]
            
            with patch('builtins.open', mock_open(read_data='invalid json')):
                with patch('json.load', side_effect=json.JSONDecodeError("test", "test", 0)):
                    db = EvolveDatabase(database_path="/test/database")
                    result = db.optimality_search()
                    
                    # 应该处理异常并返回空列表或默认值
                    assert isinstance(result, list)