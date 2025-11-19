import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/silu_and_mul.py:47-48
# 测试文件: FlagGems/tests/test_binary_pointwise_ops.py:1389-1412
# FlagGems API调用:
#   flag_gems.silu_and_mul(x, y)
# Reference实现:
#   torch.mul(torch.nn.functional.silu(x), y)
# ============================================================================


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, inp1, inp2):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_binary_pointwise_ops.py:1395
        """
        # 从FlagGems测试中复制的reference代码
        out = torch.mul(torch.nn.functional.silu(inp1), inp2)
        return out


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self):
        super(ModelFlaggems, self).__init__()
    
    def forward(self, inp1, inp2):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            out = flag_gems.silu_and_mul(inp1, inp2)
        return out


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_binary_pointwise_ops.py:1390-1391
    """
    # 使用中等大小的shape进行测试
    shape = (1024, 1024)
    dtype = torch.float32
    
    inp1 = torch.randn(shape, dtype=dtype)
    inp2 = torch.randn(shape, dtype=dtype)
    
    return [inp1, inp2]


def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    # silu_and_mul没有额外的初始化参数
    return []

