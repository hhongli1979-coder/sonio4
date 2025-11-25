import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/weight_norm.py:218-219
# 测试文件: FlagGems/tests/test_norm_ops.py:420-452
# FlagGems API调用:
#   flag_gems.weight_norm(v, g, dim)
# Reference实现:
#   torch._weight_norm(v, g, dim)
# ============================================================================


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self, dim):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, v, g):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_norm_ops.py:434
        """
        # 从FlagGems测试中复制的reference代码
        out = torch._weight_norm(v, g, self.dim)
        return out


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self, dim):
        super(ModelFlaggems, self).__init__()
        self.dim = dim
    
    def forward(self, v, g):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            out = flag_gems.weight_norm(v, g, self.dim)
        return out


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_norm_ops.py:423-429
    """
    # 使用简单的shape
    shape = (128, 64, 32)
    dim = 1
    dtype = torch.float32
    
    v = torch.randn(shape, dtype=dtype)
    # g的shape: 除了dim维度，其他维度都是1
    g = torch.randn(
        [1 if i != dim else shape[i] for i in range(len(shape))],
        dtype=dtype
    )
    
    return [v, g]


def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    dim = 1
    return [dim]

