import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dropout_p=0.0, is_causal=False, num_groups=4):
        super(Model, self).__init__()
        self.dropout_p = dropout_p
        self.is_causal = is_causal
        self.num_groups = num_groups

    def forward(self, query, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as key, indices as value
        key = var_scale
        value = indices
        
        # Grouped-Query Attention implementation
        # Repeat key and value tensors to match the number of query heads
        batch, num_heads, seq_len, head_dim = query.shape
        group_size = num_heads // self.num_groups
        
        # Reshape and repeat key and value for grouped-query attention
        # Key and value have shape (batch, num_groups, seq_len, head_dim)
        # We need to expand them to match query heads
        key_expanded = key.repeat_interleave(group_size, dim=1)
        value_expanded = value.repeat_interleave(group_size, dim=1)
        
        # torch.nn.functional.scaled_dot_product_attention
        # Computes scaled dot product attention with grouped queries
        return torch.nn.functional.scaled_dot_product_attention(
            query, key_expanded, value_expanded, attn_mask=None, 
            dropout_p=self.dropout_p, is_causal=self.is_causal
        )


def get_inputs():
    # Using shapes that are representative of large model computations in transformer models
    # For GQA with 8 query heads and 4 groups:
    # - Query: (32, 8, 1024, 64) - 8 separate query heads
    # - Key/Value: (32, 4, 1024, 64) - 4 shared key/value heads
    batch, num_query_heads, seq_len, head_dim = 32, 8, 1024, 64
    num_key_value_heads = 4  # Number of key/value heads (groups)
    
    query_shape = (batch, num_query_heads, seq_len, head_dim)
    key_value_shape = (batch, num_key_value_heads, seq_len, head_dim)
    
    query = torch.randn(query_shape, dtype=torch.bfloat16)
    key = torch.randn(key_value_shape, dtype=torch.bfloat16)
    value = torch.randn(key_value_shape, dtype=torch.bfloat16)
    return [query, key, value]


def get_init_inputs():
    # Parameters for grouped-query attention
    dropout_p = 0.0  # No dropout
    is_causal = False  # Not causal
    num_groups = 4     # Number of groups (8 heads / 4 groups = 2 heads per group)
    return [dropout_p, is_causal, num_groups]