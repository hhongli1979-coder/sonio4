import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/instance_norm.py
# 测试文件: FlagGems/tests/test_norm_ops.py:312-397
# FlagGems API调用:
#   flag_gems.instance_norm(inp, weight=weight, bias=bias,
#                           running_mean=running_mean, running_var=running_var,
#                           use_input_stats=use_input_stats, 
#                           momentum=momentum, eps=eps)
# Reference实现:
#   torch.nn.functional.instance_norm(inp, running_mean=..., running_var=..., ...)
# ============================================================================


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self, use_input_stats, momentum, eps):
        super(Model, self).__init__()
        self.use_input_stats = use_input_stats
        self.momentum = momentum
        self.eps = eps

    def forward(self, inp, weight=None, bias=None, running_mean=None, running_var=None):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_norm_ops.py:357-366
        """
        # 从FlagGems测试中复制的reference代码
        out = torch.nn.functional.instance_norm(
            inp,
            running_mean=running_mean,
            running_var=running_var,
            weight=weight,
            bias=bias,
            use_input_stats=self.use_input_stats,
            momentum=self.momentum,
            eps=self.eps,
        )
        return out


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self, use_input_stats, momentum, eps):
        super(ModelFlaggems, self).__init__()
        self.use_input_stats = use_input_stats
        self.momentum = momentum
        self.eps = eps
    
    def forward(self, inp, weight=None, bias=None, running_mean=None, running_var=None):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            out = flag_gems.instance_norm(
                inp,
                weight=weight,
                bias=bias,
                running_mean=running_mean,
                running_var=running_var,
                use_input_stats=self.use_input_stats,
                momentum=self.momentum,
                eps=self.eps,
            )
        return out


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_norm_ops.py:323-332
    """
    # 使用简单配置：4D输入，无weight/bias，无running_stats
    shape = (2, 3, 128, 128)  # (B, C, H, W)
    dtype = torch.float32
    
    inp = torch.randn(shape, dtype=dtype)
    # 简化：不使用weight/bias和running stats
    weight = None
    bias = None
    running_mean = None
    running_var = None
    
    return [inp, weight, bias, running_mean, running_var]


def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    use_input_stats = True  # 使用输入的统计信息
    momentum = 0.1
    eps = 1e-5
    
    return [use_input_stats, momentum, eps]

