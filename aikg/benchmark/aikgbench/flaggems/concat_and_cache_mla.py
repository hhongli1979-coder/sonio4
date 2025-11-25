import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, kv_cache_dtype: str):
        super(Model, self).__init__()
        self.kv_cache_dtype = kv_cache_dtype

    def forward(self, kv_c, kv, kv_cache, slot_mapping, scale):
        num_tokens = kv_c.size(0)
        kv_lora_rank = kv_c.size(1)
        entry_size = kv_cache.size(-1)
        block_size = kv_cache.size(1)

        combined = torch.cat([kv_c, kv], dim=-1)
        ref_cache = kv_cache.clone()

        for i in range(num_tokens):
            slot = slot_mapping[i].item()
            block_idx = slot // block_size
            block_offset = slot % block_size
            ref_cache[block_idx, block_offset, :kv_lora_rank] = combined[i, :kv_lora_rank]
            ref_cache[block_idx, block_offset, kv_lora_rank:entry_size] = combined[
                i, kv_lora_rank:
            ]

        return ref_cache


class ModelFlaggems(nn.Module):
    def __init__(self, kv_cache_dtype: str):
        super(ModelFlaggems, self).__init__()
        self.kv_cache_dtype = kv_cache_dtype

    def forward(self, kv_c, kv, kv_cache, slot_mapping, scale):
        import flag_gems

        with flag_gems.use_gems():
            flag_gems.concat_and_cache_mla(
                kv_c, kv, kv_cache, slot_mapping, self.kv_cache_dtype, scale
            )
        return kv_cache


def get_inputs():
    num_tokens = 32
    kv_lora_rank = 8
    qk_rope_head_dim = 16
    block_size = 4
    num_blocks = 16
    dtype = torch.float16

    kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=dtype)
    k_pe = torch.randn(num_tokens, qk_rope_head_dim, dtype=dtype)
    kv_cache = torch.zeros(num_blocks, block_size, kv_lora_rank + qk_rope_head_dim, dtype=dtype)
    slot_mapping = torch.randperm(num_blocks * block_size)[:num_tokens]
    scale = torch.tensor(0.1, dtype=torch.float32)

    return [kv_c, k_pe, kv_cache, slot_mapping.to(torch.long), scale]


def get_init_inputs():
    return ["auto"]
