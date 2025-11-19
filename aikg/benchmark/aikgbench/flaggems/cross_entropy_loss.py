import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/cross_entropy_loss.py
# 测试文件: FlagGems/tests/test_reduction_ops.py:156-197
# FlagGems API调用:
#   flag_gems.cross_entropy_loss(inp, target, weight=weight, 
#                                 ignore_index=ignore_index, 
#                                 reduction=reduction, 
#                                 label_smoothing=label_smoothing)
# Reference实现:
#   torch.nn.functional.cross_entropy(inp, target, ...)
# ============================================================================


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self, ignore_index, reduction, label_smoothing):
        super(Model, self).__init__()
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, inp, target, weight=None):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_reduction_ops.py:175-182
        """
        # 从FlagGems测试中复制的reference代码
        out = torch.nn.functional.cross_entropy(
            inp,
            target,
            weight=weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )
        return out


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self, ignore_index, reduction, label_smoothing):
        super(ModelFlaggems, self).__init__()
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.label_smoothing = label_smoothing
    
    def forward(self, inp, target, weight=None):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            out = flag_gems.cross_entropy_loss(
                inp,
                target,
                weight=weight,
                ignore_index=self.ignore_index,
                reduction=self.reduction,
                label_smoothing=self.label_smoothing,
            )
        return out


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_reduction_ops.py:164-174
    """
    # 使用简化的shape进行测试
    shape = (128, 1000)  # (batch_size, num_classes)
    dim = 1
    target_shape = list(shape)
    del target_shape[dim]
    dtype = torch.float32
    
    inp = torch.randn(shape, dtype=dtype)
    target = torch.randint(0, shape[dim] - 1, target_shape)
    # 简化起见，不使用weight
    weight = None
    
    return [inp, target, weight]


def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    ignore_index = -100
    reduction = "mean"
    label_smoothing = 0.0
    
    return [ignore_index, reduction, label_smoothing]

