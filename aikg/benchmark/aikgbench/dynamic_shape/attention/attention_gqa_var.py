import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dropout_p=0.0, is_causal=False, num_groups=4):
        super(Model, self).__init__()
        self.dropout_p = dropout_p
        self.is_causal = is_causal
        self.num_groups = num_groups

    def forward(self, query, key, value):
        # Grouped-Query Attention implementation
        # Repeat key and value tensors to match the number of query heads
        batch, num_query_heads, seq_len, head_dim = query.shape
        
        # For dynamic shape cases, we need to determine num_groups from the input shapes
        # We assume num_groups is the number of key/value heads
        num_key_value_heads = key.shape[1]
        group_size = num_query_heads // num_key_value_heads
        
        # Reshape and repeat key and value for grouped-query attention
        # Key and value have shape (batch, num_key_value_heads, seq_len, head_dim)
        # We need to expand them to match query heads
        key_expanded = key.repeat_interleave(group_size, dim=1)
        value_expanded = value.repeat_interleave(group_size, dim=1)
        
        # torch.nn.functional.scaled_dot_product_attention
        # Computes scaled dot product attention with grouped queries
        return torch.nn.functional.scaled_dot_product_attention(
            query, key_expanded, value_expanded, attn_mask=None, 
            dropout_p=self.dropout_p, is_causal=self.is_causal
        )

def get_inputs_dyn_list():
    # Grouped-Query Attention variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 4, 64, 16) (non-aligned)
    # 4 query heads, 2 key/value heads (2 groups, 2 heads per group)
    query1 = torch.randn(4, 4, 64, 16, dtype=torch.bfloat16)
    key1 = torch.randn(4, 2, 64, 16, dtype=torch.bfloat16)
    value1 = torch.randn(4, 2, 64, 16, dtype=torch.bfloat16)
    
    # Case 2: Small tensor size (4, 4, 64, 16) (aligned)
    # 4 query heads, 2 key/value heads (2 groups, 2 heads per group)
    query2 = torch.randn(4, 4, 64, 16, dtype=torch.bfloat16)
    key2 = torch.randn(4, 2, 64, 16, dtype=torch.bfloat16)
    value2 = torch.randn(4, 2, 64, 16, dtype=torch.bfloat16)
    
    # Case 3: Medium tensor size (8, 8, 128, 32) (non-aligned)
    # 8 query heads, 4 key/value heads (4 groups, 2 heads per group)
    query3 = torch.randn(8, 8, 128, 32, dtype=torch.bfloat16)
    key3 = torch.randn(8, 4, 128, 32, dtype=torch.bfloat16)
    value3 = torch.randn(8, 4, 128, 32, dtype=torch.bfloat16)
    
    # Case 4: Medium tensor size (8, 8, 128, 32) (aligned)
    # 8 query heads, 4 key/value heads (4 groups, 2 heads per group)
    query4 = torch.randn(8, 8, 128, 32, dtype=torch.bfloat16)
    key4 = torch.randn(8, 4, 128, 32, dtype=torch.bfloat16)
    value4 = torch.randn(8, 4, 128, 32, dtype=torch.bfloat16)
    
    # Case 5: Large tensor size (16, 16, 256, 64) (non-aligned)
    # 16 query heads, 8 key/value heads (8 groups, 2 heads per group)
    query5 = torch.randn(16, 16, 256, 64, dtype=torch.bfloat16)
    key5 = torch.randn(16, 8, 256, 64, dtype=torch.bfloat16)
    value5 = torch.randn(16, 8, 256, 64, dtype=torch.bfloat16)
    
    return [
        [query1, key1, value1],
        [query2, key2, value2],
        [query3, key3, value3],
        [query4, key4, value4],
        [query5, key5, value5]
    ]

def get_init_inputs():
    # Parameters for grouped-query attention
    dropout_p = 0.0  # No dropout
    is_causal = False  # Not causal
    return [dropout_p, is_causal]