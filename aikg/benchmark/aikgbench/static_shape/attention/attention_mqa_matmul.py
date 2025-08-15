import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, query, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as key, indices as value
        key = var_scale
        value = indices
        
        # Multi-Query Attention - Key component: Q @ K^T computation with shared key/value
        # This is the core matrix multiplication in attention with multi-query structure
        batch, num_query_heads, seq_len, head_dim = query.shape
        
        # For MQA, key and value have only 1 head
        # We need to repeat them to match query heads for Q @ K^T computation
        key_repeated = key.expand(-1, num_query_heads, -1, -1)
        
        # Compute Q @ K^T (scaled dot product)
        # This is the core computation that differentiates MQA from standard attention
        attention_scores = torch.matmul(query, key_repeated.transpose(-2, -1))
        
        # Scale the attention scores
        scaling_factor = float(head_dim) ** -0.5
        attention_scores = attention_scores * scaling_factor
        
        # Apply softmax to get attention weights (using fp32 for numerical stability)
        attention_scores_fp32 = attention_scores.to(torch.float32)
        attention_weights_fp32 = torch.nn.functional.softmax(attention_scores_fp32, dim=-1)
        attention_weights = attention_weights_fp32.to(query.dtype)
        
        # Compute the final attention output (weights @ V)
        # Value also needs to be expanded to match the multi-query structure
        value_repeated = value.expand(-1, num_query_heads, -1, -1)
        attention_output = torch.matmul(attention_weights, value_repeated)
        
        return attention_output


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
    # No parameters needed for multi-query attention key component
    return []