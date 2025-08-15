import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, num_groups=4):
        super(Model, self).__init__()
        self.num_groups = num_groups

    def forward(self, query, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as key, indices as value
        key = var_scale
        value = indices
        
        # Grouped-Query Attention - Key component: Q @ K^T computation with grouped heads
        # This is the core matrix multiplication in attention with grouped-query structure
        batch, num_query_heads, seq_len, head_dim = query.shape
        group_size = num_query_heads // self.num_groups
        
        # Reshape and repeat key for grouped-query attention
        # Key has shape (batch, num_groups, seq_len, head_dim)
        # We need to expand it to match query heads for Q @ K^T computation
        key_expanded = key.repeat_interleave(group_size, dim=1)
        
        # Compute Q @ K^T (scaled dot product)
        # This is the core computation that differentiates GQA from standard attention
        attention_scores = torch.matmul(query, key_expanded.transpose(-2, -1))
        
        # Scale the attention scores
        scaling_factor = float(head_dim) ** -0.5
        attention_scores = attention_scores * scaling_factor
        
        # Apply softmax to get attention weights (using fp32 for numerical stability)
        attention_scores_fp32 = attention_scores.to(torch.float32)
        attention_weights_fp32 = torch.nn.functional.softmax(attention_scores_fp32, dim=-1)
        attention_weights = attention_weights_fp32.to(query.dtype)
        
        # Compute the final attention output (weights @ V)
        # Value also needs to be expanded to match the grouped structure
        value_expanded = value.repeat_interleave(group_size, dim=1)
        attention_output = torch.matmul(attention_weights, value_expanded)
        
        return attention_output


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
    # Parameters for grouped-query attention key component
    num_groups = 4     # Number of groups (8 heads / 4 groups = 2 heads per group)
    return [num_groups]