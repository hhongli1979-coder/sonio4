import math
import torch
import torch.nn as nn


def _scaled_dot_product_attention(query, key, value, h_q, h_kv, is_causal=False):
    query = query.float()
    key = key.float()
    value = value.float()
    key = key.repeat_interleave(h_q // h_kv, dim=0)
    value = value.repeat_interleave(h_q // h_kv, dim=0)
    attn_weight = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
    if is_causal:
        s_q = query.shape[-2]
        s_k = key.shape[-2]
        attn_bias = torch.zeros(s_q, s_k, dtype=query.dtype, device=query.device)
        mask = torch.ones(s_q, s_k, dtype=torch.bool, device=query.device).tril(
            diagonal=s_k - s_q
        )
        attn_bias.masked_fill_(mask.logical_not(), float("-inf"))
        attn_weight += attn_bias
    lse = attn_weight.logsumexp(dim=-1)
    attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32)
    return attn_weight @ value, lse


def _ref_mla(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
    causal,
):
    blocked_v = blocked_k[..., :dv]
    out = torch.empty(b, s_q, h_q, dv, dtype=torch.float32, device=q.device)
    lse = torch.empty(b, h_q, s_q, dtype=torch.float32, device=q.device)
    flat_blocks = block_table.numel()

    for batch_idx in range(b):
        begin = batch_idx * max_seqlen_pad
        end = begin + cache_seqlens[batch_idx]
        key = blocked_k.view(flat_blocks * block_size, h_kv, d)[begin:end].transpose(0, 1)
        value = blocked_v.view(flat_blocks * block_size, h_kv, dv)[begin:end].transpose(0, 1)
        query = q[batch_idx].transpose(0, 1)
        attn_out, attn_lse = _scaled_dot_product_attention(
            query, key, value, h_q=h_q, h_kv=h_kv, is_causal=causal
        )
        out[batch_idx] = attn_out.transpose(0, 1)
        lse[batch_idx] = attn_lse
    return out, lse


class Model(nn.Module):
    def __init__(
        self,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    ):
        super(Model, self).__init__()
        self.max_seqlen_pad = max_seqlen_pad
        self.block_size = block_size
        self.b = b
        self.s_q = s_q
        self.h_q = h_q
        self.h_kv = h_kv
        self.d = d
        self.dv = dv
        self.causal = causal

    def forward(self, q, block_table, blocked_k, cache_seqlens):
        out, _ = _ref_mla(
            q,
            block_table,
            blocked_k,
            self.max_seqlen_pad,
            self.block_size,
            self.b,
            self.s_q,
            cache_seqlens,
            self.h_q,
            self.h_kv,
            self.d,
            self.dv,
            self.causal,
        )
        return out


class ModelFlaggems(nn.Module):
    def __init__(
        self,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    ):
        super(ModelFlaggems, self).__init__()
        self.max_seqlen_pad = max_seqlen_pad
        self.block_size = block_size
        self.b = b
        self.s_q = s_q
        self.h_q = h_q
        self.h_kv = h_kv
        self.d = d
        self.dv = dv
        self.causal = causal

    def forward(self, q, block_table, blocked_k, cache_seqlens):
        import flag_gems

        with flag_gems.use_gems():
            out = flag_gems.flash_mla(
                q,
                block_table,
                blocked_k,
                self.max_seqlen_pad,
                self.block_size,
                self.b,
                self.s_q,
                cache_seqlens,
                self.h_q,
                self.h_kv,
                self.d,
                self.dv,
                self.causal,
            )
        return out


def get_inputs():
    dtype = torch.bfloat16
    seqlen = 1024
    b = 128
    s_q = 1
    h_q = 128
    h_kv = 1
    d = 576
    dv = 512
    block_size = 64
    cache_seqlens = torch.tensor(
        [seqlen + 2 * i for i in range(b)], dtype=torch.int32
    )
    max_cache = cache_seqlens.max().item()
    max_seqlen_pad = ((max_cache + 255) // 256) * 256

    q = torch.randn(b, s_q, h_q, d, dtype=dtype)
    block_table = torch.arange(
        b * max_seqlen_pad // block_size, dtype=torch.int32
    ).view(b, max_seqlen_pad // block_size)
    blocked_k = torch.randn(
        block_table.numel(), block_size, h_kv, d, dtype=dtype
    )

    return [q, block_table, blocked_k, cache_seqlens]


def get_init_inputs():
    seqlen = 1024
    b = 128
    block_size = 64
    max_cache = seqlen + 2 * (b - 1)
    max_seqlen_pad = ((max_cache + 255) // 256) * 256
    return [max_seqlen_pad, block_size, b, 1, 128, 1, 576, 512, True]
