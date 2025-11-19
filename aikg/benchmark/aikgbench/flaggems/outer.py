import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/outer.py:36-37
# 测试文件: FlagGems/tests/test_blas_ops.py:223-241
# FlagGems API调用:
#   flag_gems.outer(inp, weight)
# Reference实现:
#   torch.outer(inp1, inp2)
# ============================================================================


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, inp1, inp2):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_blas_ops.py:229
        """
        # 从FlagGems测试中复制的reference代码
        out = torch.outer(inp1, inp2)
        return out


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self):
        super(ModelFlaggems, self).__init__()
    
    def forward(self, inp1, inp2):
        """调用FlagGems API"""
        import flag_gems
        out = flag_gems.outer(inp1, inp2)
        return out


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_blas_ops.py:224-225
    """
    # outer算子需要两个1维向量
    M = 1024
    N = 1024
    dtype = torch.float32
    
    inp1 = torch.randn(M, dtype=dtype)
    inp2 = torch.randn(N, dtype=dtype)
    
    return [inp1, inp2]


def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    # outer没有额外的初始化参数
    return []

