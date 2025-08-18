import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs KV cache update operation.
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, newkv, layer_id, cache_in, token_offset, seqlen):
        """
        Update KV cache with newkv according to token_offset and seqlen.

        Args:
            newkv: [ntokens, hidden_size]
            layer_id: [1] (int tensor)
            cache_in: [layer, batch, max_seqlen, hidden_size]
            token_offset: [batch] (int tensor)
            seqlen: [batch] (int tensor)

        Returns:
            cache_out: [layer, batch, max_seqlen, hidden_size]
        """
        # Clone cache_in to cache_out
        cache_out = cache_in.clone()
        layer_id_val = layer_id.item() if layer_id.numel(
        ) == 1 else int(layer_id[0].item())
        batch = seqlen.shape[0]
        hidden_size = newkv.shape[1]
        prefix_ntokens = 0
        for i in range(batch):
            for j in range(seqlen[i].item()):
                pos = token_offset[i].item() - seqlen[i].item() + j
                cache_out[layer_id_val, i, pos,
                          :] = newkv[prefix_ntokens + j, :]
            prefix_ntokens += seqlen[i].item()
        return cache_out


# Default parameters for kv_cache operation
default_params = {
    'layer': 28,
    'layer_id': 0,
    'batch': 16,
    'max_seqlen': 384,
    'hidden_size': 1024
}


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_kv_cache_operation.py
    """
    layer = default_params['layer']
    layer_id = default_params['layer_id']
    batch = default_params['batch']
    max_seqlen = default_params['max_seqlen']
    hidden_size = default_params['hidden_size']
    seqlen = torch.randint(1, max_seqlen // 2, (batch,), dtype=torch.int32)
    token_offset = seqlen.clone()
    ntokens = seqlen.sum().item()
    newkv = (torch.rand(ntokens, hidden_size) - 0.5) * 10  # [-5, 5]
    newkv = newkv.to(torch.float16)
    cache_in = torch.zeros(layer, batch, max_seqlen,
                           hidden_size, dtype=torch.float16)
    layer_id_tensor = torch.tensor([layer_id], dtype=torch.int32)
    return [newkv, layer_id_tensor, cache_in, token_offset, seqlen]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For kv_cache operation, no extra init params needed.
    """
    return []
