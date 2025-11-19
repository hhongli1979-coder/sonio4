import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/topk_softmax.py
# 测试文件: FlagGems/tests/test_reduction_ops.py:1630-1660
# FlagGems API调用:
#   flag_gems.topk_softmax(topk_weights, topk_indices, token_expert_indices, gating_output)
#   注意：这是inplace操作，修改topk_weights, topk_indices, token_expert_indices
# Reference实现:
#   topk_softmax_torch_reference函数
# ============================================================================


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self, topk):
        super(Model, self).__init__()
        self.topk = topk

    def forward(self, topk_weights, topk_indices, token_expert_indices, gating_output):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_reduction_ops.py:topk_softmax_torch_reference
        """
        # 从FlagGems测试中复制的reference代码
        probs = torch.softmax(gating_output, dim=-1)
        topk_values, topk_idxs = torch.topk(
            probs, k=self.topk, dim=-1, largest=True, sorted=True
        )
        num_tokens = gating_output.shape[0]
        source_rows = (
            torch.arange(self.topk, device=gating_output.device, dtype=torch.int32).view(1, -1)
            * num_tokens
            + torch.arange(num_tokens, device=gating_output.device, dtype=torch.int32).view(-1, 1)
        )
        
        # 模拟inplace操作：复制结果到输入tensor
        topk_weights.copy_(topk_values)
        topk_indices.copy_(topk_idxs)
        token_expert_indices.copy_(source_rows)
        
        return topk_weights, topk_indices, token_expert_indices


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self, topk):
        super(ModelFlaggems, self).__init__()
        self.topk = topk
    
    def forward(self, topk_weights, topk_indices, token_expert_indices, gating_output):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            flag_gems.topk_softmax(topk_weights, topk_indices, token_expert_indices, gating_output)
        # 返回被修改的tensors
        return topk_weights, topk_indices, token_expert_indices


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_reduction_ops.py:1638-1646
    """
    num_tokens = 128
    num_experts = 16
    topk = 2
    index_dtype = torch.int64
    
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32)
    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32)
    topk_indices = torch.empty((num_tokens, topk), dtype=index_dtype)
    token_expert_indices = torch.empty((num_tokens, topk), dtype=torch.int32)
    
    return [topk_weights, topk_indices, token_expert_indices, gating_output]


def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    topk = 2
    return [topk]

