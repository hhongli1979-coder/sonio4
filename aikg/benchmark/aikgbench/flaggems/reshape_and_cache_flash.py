import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, kv_cache_dtype: str):
        super(Model, self).__init__()
        self.kv_cache_dtype = kv_cache_dtype

    def forward(
        self,
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
    ):
        num_tokens = key.size(0)
        block_size = key_cache.size(1)
        block_indices = torch.div(slot_mapping, block_size, rounding_mode="floor")
        block_offsets = slot_mapping % block_size

        for i in range(num_tokens):
            block_idx = block_indices[i].item()
            block_offset = block_offsets[i].item()
            key_cache[block_idx, block_offset, :, :] = key[i]
            value_cache[block_idx, block_offset, :, :] = value[i]

        return key_cache, value_cache


class ModelFlaggems(nn.Module):
    def __init__(self, kv_cache_dtype: str):
        super(ModelFlaggems, self).__init__()
        self.kv_cache_dtype = kv_cache_dtype

    def forward(
        self,
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
    ):
        import flag_gems

        with flag_gems.use_gems():
            flag_gems.reshape_and_cache_flash(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                self.kv_cache_dtype,
                k_scale,
                v_scale,
            )
        return key_cache, value_cache


def get_inputs():
    num_tokens = 32
    num_heads = 4
    head_size = 64
    block_size = 8
    num_blocks = 64
    dtype = torch.float16
    x = 16 // torch.tensor([], dtype=dtype).element_size()

    key = torch.randn(num_tokens, num_heads, head_size, dtype=dtype)
    value = torch.randn_like(key)
    key_cache = torch.zeros(
        num_blocks, block_size, num_heads, head_size, dtype=dtype
    )
    value_cache = torch.zeros(num_blocks, block_size, num_heads, head_size, dtype=dtype)
    slot_mapping = torch.randperm(num_blocks * block_size)[:num_tokens]
    k_scale = (key.abs().amax() / 64.0).to(torch.float32)
    v_scale = (value.abs().amax() / 64.0).to(torch.float32)

    return [
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping.to(torch.long),
        k_scale,
        v_scale,
    ]


def get_init_inputs():
    return ["auto"]
