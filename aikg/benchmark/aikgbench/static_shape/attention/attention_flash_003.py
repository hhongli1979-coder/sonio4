import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dropout_p=0.1, is_causal=False):
        super(Model, self).__init__()
        self.dropout_p = dropout_p
        self.is_causal = is_causal

    def forward(self, query, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as key, indices as value
        key = var_scale
        value = indices
        
        # torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False)
        # Computes scaled dot product attention on query, key and value tensors, using an optional attention mask if passed,
        # and applying dropout if a probability greater than 0.0 is specified.
        # This is a flash attention implementation with dropout.
        # This is the core computation in transformer models for relating different positions of the input sequence.
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=None, dropout_p=self.dropout_p, is_causal=self.is_causal
        )


def get_inputs():
    # Using shapes that are representative of large model computations in transformer models with dropout
    # Shape (8, 16, 256, 128) represents:
    # - 8 batches
    # - 16 attention heads
    # - 256 sequence length
    # - 128 head dimension
    batch, num_heads, seq_len, head_dim = 8, 16, 256, 128
    shape = (batch, num_heads, seq_len, head_dim)
    
    query = torch.randn(shape, dtype=torch.float16)
    key = torch.randn(shape, dtype=torch.float16)
    value = torch.randn(shape, dtype=torch.float16)
    return [query, key, value]


def get_init_inputs():
    # Parameters for scaled_dot_product_attention
    params = {
        'dropout_p': 0.1,  # 10% dropout
        'is_causal': False  # Not causal
    }
    return []