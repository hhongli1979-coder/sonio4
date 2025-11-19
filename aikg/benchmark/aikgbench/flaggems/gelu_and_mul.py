import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/gelu_and_mul.py:118-119
# 测试文件: FlagGems/tests/test_binary_pointwise_ops.py:975-999
# FlagGems API调用:
#   flag_gems.gelu_and_mul(x, y, approximate="none")
# Reference实现:
#   torch.mul(torch.nn.functional.gelu(x, approximate=approximate), y)
# ============================================================================


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self, approximate):
        super(Model, self).__init__()
        self.approximate = approximate

    def forward(self, inp1, inp2):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_binary_pointwise_ops.py:981-983
        """
        # 从FlagGems测试中复制的reference代码
        out = torch.mul(
            torch.nn.functional.gelu(inp1, approximate=self.approximate), inp2
        )
        return out


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self, approximate):
        super(ModelFlaggems, self).__init__()
        self.approximate = approximate
    
    def forward(self, inp1, inp2):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            out = flag_gems.gelu_and_mul(inp1, inp2, self.approximate)
        return out


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_binary_pointwise_ops.py:976-977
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
    # approximate 可以是 "none" 或 "tanh"
    # 这里使用 "none" 作为默认值
    approximate = "none"
    
    return [approximate]

