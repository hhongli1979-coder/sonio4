import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/skip_layernorm.py
# 测试文件: FlagGems/tests/test_norm_ops.py:572-599
# FlagGems API调用:
#   flag_gems.skip_layer_norm(inp, residual, normalized_shape, weight=weight, bias=bias, eps=eps)
# Reference实现:
#   torch.layer_norm(inp + residual, normalized_shape, weight=weight, bias=bias, eps=eps)
# ============================================================================


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self, normalized_shape, eps):
        super(Model, self).__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, inp, residual, weight, bias):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_norm_ops.py:588-594
        """
        # 从FlagGems测试中复制的reference代码
        out = torch.layer_norm(
            inp + residual,
            list(self.normalized_shape),
            weight=weight,
            bias=bias,
            eps=self.eps,
        )
        return out


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self, normalized_shape, eps):
        super(ModelFlaggems, self).__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
    
    def forward(self, inp, residual, weight, bias):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            out = flag_gems.skip_layer_norm(
                inp, residual, list(self.normalized_shape), 
                weight=weight, bias=bias, eps=self.eps
            )
        return out


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_norm_ops.py:577-580
    """
    shape = (1024, 4096)
    N = shape[1]
    layer_shape = [N,]
    dtype = torch.float32
    
    inp = torch.randn(shape[:2], dtype=dtype)
    residual = torch.randn(shape[:2], dtype=dtype)
    weight = torch.randn(layer_shape, dtype=dtype)
    bias = torch.randn(layer_shape, dtype=dtype)
    
    return [inp, residual, weight, bias]


def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    shape = (1024, 4096)
    N = shape[1]
    normalized_shape = (N,)
    eps = 1e-5
    
    return [normalized_shape, eps]

