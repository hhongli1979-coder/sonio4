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


def get_inputs_dyn_list():
    # Multi-query attention matmul variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (1, 2, 15, 15) query, (1, 1, 15, 15) key/value (non-aligned)
    query1 = torch.randn(1, 2, 15, 15, dtype=torch.bfloat16)
    key1 = torch.randn(1, 1, 15, 15, dtype=torch.bfloat16)
    value1 = torch.randn(1, 1, 15, 15, dtype=torch.bfloat16)
    
    # Case 2: Small tensor size (1, 2, 31, 31) query, (1, 1, 31, 31) key/value (non-aligned)
    query2 = torch.randn(1, 2, 31, 31, dtype=torch.bfloat16)
    key2 = torch.randn(1, 1, 31, 31, dtype=torch.bfloat16)
    value2 = torch.randn(1, 1, 31, 31, dtype=torch.bfloat16)
    
    # Case 3: Small tensor size (1, 2, 32, 32) query, (1, 1, 32, 32) key/value (aligned)
    query3 = torch.randn(1, 2, 32, 32, dtype=torch.bfloat16)
    key3 = torch.randn(1, 1, 32, 32, dtype=torch.bfloat16)
    value3 = torch.randn(1, 1, 32, 32, dtype=torch.bfloat16)
    
    # Case 4: Medium tensor size (4, 4, 63, 63) query, (4, 1, 63, 63) key/value (non-aligned)
    query4 = torch.randn(4, 4, 63, 63, dtype=torch.bfloat16)
    key4 = torch.randn(4, 1, 63, 63, dtype=torch.bfloat16)
    value4 = torch.randn(4, 1, 63, 63, dtype=torch.bfloat16)
    
    # Case 5: Medium tensor size (4, 4, 64, 64) query, (4, 1, 64, 64) key/value (aligned)
    query5 = torch.randn(4, 4, 64, 64, dtype=torch.bfloat16)
    key5 = torch.randn(4, 1, 64, 64, dtype=torch.bfloat16)
    value5 = torch.randn(4, 1, 64, 64, dtype=torch.bfloat16)
    
    # Case 6: Large tensor size (8, 8, 127, 127) query, (8, 1, 127, 127) key/value (non-aligned)
    query6 = torch.randn(8, 8, 127, 127, dtype=torch.bfloat16)
    key6 = torch.randn(8, 1, 127, 127, dtype=torch.bfloat16)
    value6 = torch.randn(8, 1, 127, 127, dtype=torch.bfloat16)
    
    # Case 7: Large tensor size (8, 8, 128, 128) query, (8, 1, 128, 128) key/value (aligned)
    query7 = torch.randn(8, 8, 128, 128, dtype=torch.bfloat16)
    key7 = torch.randn(8, 1, 128, 128, dtype=torch.bfloat16)
    value7 = torch.randn(8, 1, 128, 128, dtype=torch.bfloat16)
    
    # Case 8: Very large tensor size (16, 16, 255, 255) query, (16, 1, 255, 255) key/value (non-aligned)
    query8 = torch.randn(16, 16, 255, 255, dtype=torch.bfloat16)
    key8 = torch.randn(16, 1, 255, 255, dtype=torch.bfloat16)
    value8 = torch.randn(16, 1, 255, 255, dtype=torch.bfloat16)
    
    # Case 9: Very large tensor size (16, 16, 256, 256) query, (16, 1, 256, 256) key/value (aligned)
    query9 = torch.randn(16, 16, 256, 256, dtype=torch.bfloat16)
    key9 = torch.randn(16, 1, 256, 256, dtype=torch.bfloat16)
    value9 = torch.randn(16, 1, 256, 256, dtype=torch.bfloat16)
    
    # Case 10: Extreme tensor size (32, 8, 511, 64) query, (32, 1, 511, 64) key/value (non-aligned)
    query10 = torch.randn(32, 8, 511, 64, dtype=torch.bfloat16)
    key10 = torch.randn(32, 1, 511, 64, dtype=torch.bfloat16)
    value10 = torch.randn(32, 1, 511, 64, dtype=torch.bfloat16)
    
    return [
        [query1, key1, value1],
        [query2, key2, value2],
        [query3, key3, value3],
        [query4, key4, value4],
        [query5, key5, value5],
        [query6, key6, value6],
        [query7, key7, value7],
        [query8, key8, value8],
        [query9, key9, value9],
        [query10, key10, value10]
    ]


def get_init_inputs():
    # No parameters needed for multi-query attention matmul
    return []