import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dropout_p=0.0, is_causal=False):
        super(Model, self).__init__()
        self.dropout_p = dropout_p
        self.is_causal = is_causal

    def forward(self, query, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as key, indices as value
        key = var_scale
        value = indices
        
        # Multi-Query Attention implementation
        # Repeat key and value tensors to match the number of query heads
        batch, num_heads, seq_len, head_dim = query.shape
        
        # For MQA, key and value have only 1 head
        # We need to repeat them to match query heads
        key_repeated = key.expand(-1, num_heads, -1, -1)
        value_repeated = value.expand(-1, num_heads, -1, -1)
        
        # torch.nn.functional.scaled_dot_product_attention
        # Computes scaled dot product attention with multi-query
        return torch.nn.functional.scaled_dot_product_attention(
            query, key_repeated, value_repeated, attn_mask=None, 
            dropout_p=self.dropout_p, is_causal=self.is_causal
        )


def get_inputs():
    # Using shapes that are representative of large model computations in transformer models
    # For MQA with 8 query heads:
    # - Query: (32, 8, 1024, 64) - 8 separate query heads
    # - Key/Value: (32, 1, 1024, 64) - 1 shared key/value head
    batch, num_query_heads, seq_len, head_dim = 32, 8, 1024, 64
    num_key_value_heads = 1  # Number of key/value heads (1 for MQA)
    
    query_shape = (batch, num_query_heads, seq_len, head_dim)
    key_value_shape = (batch, num_key_value_heads, seq_len, head_dim)
    
    query = torch.randn(query_shape, dtype=torch.bfloat16)
    key = torch.randn(key_value_shape, dtype=torch.bfloat16)
    value = torch.randn(key_value_shape, dtype=torch.bfloat16)
    return [query, key, value]


def get_init_inputs():
    # Parameters for multi-query attention
    dropout_p = 0.0  # No dropout
    is_causal = False  # Not causal
    return [dropout_p, is_causal]