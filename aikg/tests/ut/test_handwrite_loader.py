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
HandwriteLoader和HandwriteSampler的单元测试 - 精简版
只测试核心流程
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, AsyncMock
from ai_kernel_generator.utils.handwrite_loader import HandwriteLoader, HandwriteSampler


@pytest.fixture
def temp_handwrite_dir():
    """创建临时的手写文件目录结构"""
    temp_dir = tempfile.mkdtemp()
    
    # HandwriteLoader期望的结构:
    # project_root / "resources" / "docs" / "triton_docs" / "hand_write"
    # project_root.parent / "benchmark" / "aikgbench" / "static_shape"
    # 所以我们Mock project_root = temp_dir，然后创建对应结构
    
    handwrite_base = Path(temp_dir) / "resources" / "docs" / "triton_docs" / "hand_write"
    improvements_dir = handwrite_base / "improvements"
    triton_docs_dir = handwrite_base / "triton_docs"
    benchmark_dir = Path(temp_dir).parent / "benchmark" / "aikgbench" / "static_shape"
    
    improvements_dir.mkdir(parents=True)
    triton_docs_dir.mkdir(parents=True)
    benchmark_dir.mkdir(parents=True)
    
    # 创建5个测试文件
    test_files = [
        ("relu_001", "ReLU activation"),
        ("gelu_001", "GELU activation"),
        ("matmul_001", "Matrix multiplication"),
        ("layernorm_001", "Layer normalization"),
        ("softmax_001", "Softmax function"),
    ]
    
    for name, desc in test_files:
        (improvements_dir / f"{name}.md").write_text(f"# {desc}\nOptimization for {name}")
        (triton_docs_dir / f"{name}.py").write_text(f"# Triton {name}\n@triton.jit\ndef kernel(): pass")
        (benchmark_dir / f"{name}.py").write_text(f"# Torch {name}\ndef func(): pass")
    
    yield {
        'temp_dir': temp_dir,
        'benchmark_dir': benchmark_dir,
        'improvements_dir': improvements_dir,
        'triton_docs_dir': triton_docs_dir,
        'test_files': test_files
    }
    
    shutil.rmtree(temp_dir)
    shutil.rmtree(benchmark_dir.parent.parent)


class TestHandwriteLoaderCore:
    """测试HandwriteLoader核心功能"""
    
    def test_load_and_read(self, temp_handwrite_dir):
        """测试1: 加载所有文件并读取内容"""
        with patch('ai_kernel_generator.utils.handwrite_loader.get_project_root') as mock_root:
            mock_root.return_value = str(temp_handwrite_dir['temp_dir'])
            
            loader = HandwriteLoader(dsl="triton")
            
            # 验证加载
            assert len(loader._all_data_pairs) == 5
            assert len(loader._selected_data_pairs) == 5
            
            # 验证读取
            first_pair = loader._all_data_pairs[0]
            content = loader.read_pair_content(first_pair)
            
            assert isinstance(content, dict)
            assert all(k in content for k in ['name', 'torch_code', 'triton_code', 'improvement'])
            assert 'Triton' in content['triton_code']
            assert 'Torch' in content['torch_code']
    
    @pytest.mark.asyncio
    async def test_select_with_mock_llm(self, temp_handwrite_dir):
        """测试2: LLM筛选功能（Mock）"""
        with patch('ai_kernel_generator.utils.handwrite_loader.get_project_root') as mock_root:
            mock_root.return_value = str(temp_handwrite_dir['temp_dir'])
            
            loader = HandwriteLoader(
                dsl="triton",
                op_name="relu_op",
                task_desc="ReLU activation",
                config={'agent_model_config': {'default': {}}}
            )
            
            with patch('ai_kernel_generator.utils.handwrite_loader.Selector') as MockSelector:
                mock_selector = MockSelector.return_value
                mock_selector.run = AsyncMock(return_value=['relu_001', 'gelu_001'])
                
                await loader.select_relevant_pairs()
                
                assert len(loader._selected_data_pairs) == 2
                selected_names = {p['name'] for p in loader._selected_data_pairs}
                assert selected_names == {'relu_001', 'gelu_001'}


class TestHandwriteSamplerCore:
    """测试HandwriteSampler核心功能"""
    
    @pytest.fixture
    def mock_loader(self):
        """创建Mock的HandwriteLoader"""
        loader = Mock(spec=HandwriteLoader)
        
        mock_pairs = [
            {'name': f'opt_{i:02d}', 'torch_file': Path(f'/tmp/opt_{i:02d}.py'),
             'triton_file': Path(f'/tmp/opt_{i:02d}.py'), 
             'improvement_file': Path(f'/tmp/opt_{i:02d}.md')}
            for i in range(10)
        ]
        
        loader.get_selected_pairs.return_value = mock_pairs
        loader.read_pair_content.side_effect = lambda p: {
            'name': p['name'],
            'torch_code': f"torch {p['name']}",
            'triton_code': f"triton {p['name']}",
            'improvement': f"improve {p['name']}"
        }
        
        return loader
    
    def test_basic_sampling(self, mock_loader):
        """测试3: 基本采样和不重复"""
        sampler = HandwriteSampler(loader=mock_loader, sample_num=3)
        
        # 第一次采样
        s1 = sampler.sample()
        assert len(s1) == 3
        
        # 第二次采样不重复
        s2 = sampler.sample()
        assert len(s2) == 3
        names1 = {x['name'] for x in s1}
        names2 = {x['name'] for x in s2}
        assert len(names1 & names2) == 0  # 无交集
    
    def test_reset_when_exhausted(self, mock_loader):
        """测试4: 用完后自动重置"""
        sampler = HandwriteSampler(loader=mock_loader, sample_num=3)
        
        # 采样3次 = 9个
        for _ in range(3):
            sampler.sample()
        
        # 第4次只剩1个
        s4 = sampler.sample()
        assert len(s4) == 1
        
        # 第5次重置后又是3个
        s5 = sampler.sample()
        assert len(s5) == 3
    
    def test_independent_samplers(self, mock_loader):
        """测试5: 多个sampler独立性"""
        samplers = [HandwriteSampler(loader=mock_loader, sample_num=2) for _ in range(3)]
        
        # 每个独立采样
        results = [s.sample() for s in samplers]
        
        # 都能正常采样
        assert all(len(r) == 2 for r in results)
        
        # 各自的状态独立
        assert all(len(s._used_indices) == 2 for s in samplers)


class TestMultiRoundScenario:
    """测试多轮采样场景"""
    
    @pytest.fixture
    def setup_samplers(self):
        """设置测试用的samplers"""
        loader = Mock(spec=HandwriteLoader)
        
        mock_pairs = [
            {'name': f'opt_{i:02d}', 'torch_file': Path(f'/tmp/opt_{i:02d}.py'),
             'triton_file': Path(f'/tmp/opt_{i:02d}.py'),
             'improvement_file': Path(f'/tmp/opt_{i:02d}.md')}
            for i in range(6)
        ]
        
        loader.get_selected_pairs.return_value = mock_pairs
        loader.read_pair_content.side_effect = lambda p: {
            'name': p['name'],
            'torch_code': f"code {p['name']}",
            'triton_code': f"code {p['name']}",
            'improvement': f"improve {p['name']}"
        }
        
        return loader
    
    def test_multi_island_multi_round(self, setup_samplers):
        """测试6: 多岛屿多轮采样"""
        num_islands = 3
        num_rounds = 2
        sample_num = 2
        
        # 每个岛屿独立sampler
        island_samplers = [
            HandwriteSampler(loader=setup_samplers, sample_num=sample_num)
            for _ in range(num_islands)
        ]
        
        # 模拟2轮
        for round_idx in range(num_rounds):
            for island_idx in range(num_islands):
                suggestions = island_samplers[island_idx].sample()
                assert 1 <= len(suggestions) <= sample_num
        
        # 验证每个岛屿都采样到了多个不同的建议
        for sampler in island_samplers:
            # 2轮 × 2个 = 4个采样
            assert len(sampler._used_indices) >= 3


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
