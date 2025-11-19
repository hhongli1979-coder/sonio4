import torch
import torch.nn as nn
from typing import Optional

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/rotary_embedding.py
# 测试文件: FlagGems/tests/test_special_ops.py:172-219
# FlagGems API调用:
#   flag_gems.apply_rotary_pos_emb(q, k, cos, sin, position_ids=position_ids, rotary_interleaved=rotary_interleaved)
# Reference实现:
#   torch_apply_rotary_pos_emb函数
# ============================================================================


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rotate_interleave(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self, rotary_interleaved):
        super(Model, self).__init__()
        self.rotary_interleaved = rotary_interleaved

    def forward(self, q, k, cos, sin, position_ids: Optional[torch.Tensor] = None):
        """
        精确复制FlagGems测试中的reference实现
        Reference代码位于: test_special_ops.py:133-161
        """
        # 从FlagGems测试中复制的reference代码
        q = q.float()
        k = k.float()
        if position_ids is None:
            cos = cos[None, : q.size(-3), None, :]
            sin = sin[None, : q.size(-3), None, :]
        else:
            cos = cos[position_ids].unsqueeze(-2)  # [bs, seq_len, 1, dim/2]
            sin = sin[position_ids].unsqueeze(-2)  # [bs, seq_len, 1, dim/2]
        if self.rotary_interleaved:
            cos = torch.repeat_interleave(cos, 2, dim=-1)  # [bs, seq_len, 1, dim]
            sin = torch.repeat_interleave(sin, 2, dim=-1)  # [bs, seq_len, 1, dim]
            rotate_fn = rotate_interleave
        else:
            cos = torch.cat([cos, cos], dim=-1)  # [bs, seq_len, 1, dim]
            sin = torch.cat([sin, sin], dim=-1)  # [bs, seq_len, 1, dim]
            rotate_fn = rotate_half

        q_embed = (q * cos) + (rotate_fn(q) * sin)
        k_embed = (k * cos) + (rotate_fn(k) * sin)

        return q_embed, k_embed


class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self, rotary_interleaved):
        super(ModelFlaggems, self).__init__()
        self.rotary_interleaved = rotary_interleaved
    
    def forward(self, q, k, cos, sin, position_ids: Optional[torch.Tensor] = None):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            q_embed, k_embed = flag_gems.apply_rotary_pos_emb(
                q=q,
                k=k,
                cos=cos,
                sin=sin,
                position_ids=position_ids,
                rotary_interleaved=self.rotary_interleaved,
            )
        return q_embed, k_embed


def get_rope_cos_sin(max_seq_len, head_dim, dtype, device="cpu"):
    """生成RoPE的cos和sin缓存"""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    return cos, sin


def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    测试代码位于: test_special_ops.py:182-193
    """
    batch_size = 2
    max_seq_len = 512
    seq_len = 128
    q_heads = 8
    k_heads = 8
    head_dim = 64
    dtype = torch.float32
    
    q = torch.randn((batch_size, seq_len, q_heads, head_dim), dtype=dtype)
    k = torch.randn((batch_size, seq_len, k_heads, head_dim), dtype=dtype)
    position_ids = torch.randint(0, max_seq_len, (batch_size, seq_len))
    cos, sin = get_rope_cos_sin(max_seq_len, head_dim, dtype)
    
    return [q, k, cos, sin, position_ids]


def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    rotary_interleaved = False
    return [rotary_interleaved]

