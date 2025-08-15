import torch
import torch.nn as nn
import math


class Model(nn.Module):
    def __init__(self, layout=1):
        super(Model, self).__init__()
        self.layout = layout

    def forward(self, query, key, cos, sin):
        # Apply rotary position embedding
        # This operation is commonly used in neural networks for:
        # - Implementing rotary position embeddings in transformer models (e.g., RoFormer, LLaMA)
        # - Adding positional information to queries and keys in attention mechanisms
        # - Enabling better extrapolation to longer sequences than seen during training
        
        # Apply rotary embedding to query and key
        # This rotates pairs of elements in the last dimension using cos and sin values
        def rotate_half(x):
            # Rearrange the last dimension to separate even and odd indices
            x1 = x[..., ::2]
            x2 = x[..., 1::2]
            # Stack them in reverse order with negation to create the rotation
            return torch.stack((-x2, x1), dim=-1).reshape_as(x)
        
        # Apply the rotation
        query_rot = (query * cos) + (rotate_half(query) * sin)
        key_rot = (key * cos) + (rotate_half(key) * sin)
        
        return query_rot, key_rot


def get_inputs_dyn_list():
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (1, 256, 32, 128) represents:
    # - 1 batch
    # - 256 sequence length 
    # - 32 head
    # - 128 head dimension
    query1 = torch.randn(1, 256, 32, 128, dtype=torch.float32)
    key1 = torch.randn(1, 256, 32, 128, dtype=torch.float32)
    cos1 = torch.randn(1, 256, 32, 128, dtype=torch.float32)
    sin1 = torch.randn(1, 256, 32, 128, dtype=torch.float32)
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (1, 125, 32, 256) represents:
    # - 1 batch
    # - 125 sequence length 
    # - 32 head
    # - 256 head dimension
    query2 = torch.randn(1, 125, 32, 256, dtype=torch.float32)
    key2 = torch.randn(1, 125, 32, 256, dtype=torch.float32)
    cos2 = torch.randn(1, 125, 32, 256, dtype=torch.float32)
    sin2 = torch.randn(1, 125, 32, 256, dtype=torch.float32)
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (1, 512, 32, 192) represents:
    # - 1 batch
    # - 512 sequence length 
    # - 32 head
    # - 192 head dimension
    query3 = torch.randn(1, 512, 32, 192, dtype=torch.float32)
    key3 = torch.randn(1, 512, 32, 192, dtype=torch.float32)
    cos3 = torch.randn(1, 512, 32, 192, dtype=torch.float32)
    sin3 = torch.randn(1, 512, 32, 192, dtype=torch.float32)
    
    # Case 4: Large batch size
    # Shape (1, 1024, 64, 256) represents:
    # - 1 batch
    # - 1024 sequence length 
    # - 64 head
    # - 256 head dimension
    query4 = torch.randn(1, 1024, 64, 256, dtype=torch.float32)
    key4 = torch.randn(1, 1024, 64, 256, dtype=torch.float32)
    cos4 = torch.randn(1, 1024, 64, 256, dtype=torch.float32)
    sin4 = torch.randn(1, 1024, 64, 256, dtype=torch.float32)
    
    return [
        [query1, key1, cos1, sin1],  # Case 1 inputs
        [query2, key2, cos2, sin2],  # Case 2 inputs
        [query3, key3, cos3, sin3],  # Case 3 inputs
        [query4, key4, cos4, sin4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Parameters for apply_rotary_pos_emb
    params = {
        'layout': 1  # Layout parameter
    }
    return []