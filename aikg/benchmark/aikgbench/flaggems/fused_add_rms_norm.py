import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/fused_add_rms_norm.py
# 测试文件: FlagGems/tests/test_norm_ops.py:605-637
# FlagGems API调用:
#   flag_gems.fused_add_rms_norm(inp, residual, normalized_shape, weight=weight, eps=eps)
# Reference实现:
#   见测试文件中的_torch_fused_add_rms_norm函数
# ============================================================================


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self, normalized_shape, eps):
        super(Model, self).__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, inp, residual, weight):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_norm_ops.py:619-623
        """
        # 从FlagGems测试中复制的reference代码
        x = inp + residual
        variance = x.pow(2).mean(-1, keepdim=True)
        hidden_states = x * torch.rsqrt(variance + self.eps)
        output = weight * hidden_states
        new_residual = x
        return output, new_residual


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self, normalized_shape, eps):
        super(ModelFlaggems, self).__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
    
    def forward(self, inp, residual, weight):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            output, new_residual = flag_gems.fused_add_rms_norm(
                inp, residual, list(self.normalized_shape), 
                weight=weight, eps=self.eps
            )
        return output, new_residual


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_norm_ops.py:610-612
    """
    # 使用中等大小的shape进行测试
    shape = (1024, 4096)
    N = shape[1]
    layer_shape = [N,]
    dtype = torch.float32
    
    inp = torch.randn(shape[:2], dtype=dtype)
    residual = torch.randn(shape[:2], dtype=dtype)
    weight = torch.randn(layer_shape, dtype=dtype)
    
    return [inp, residual, weight]


def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    shape = (1024, 4096)
    N = shape[1]
    normalized_shape = (N,)
    eps = 1e-5
    
    return [normalized_shape, eps]

