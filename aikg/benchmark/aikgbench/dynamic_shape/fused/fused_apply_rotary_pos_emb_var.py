import torch
import torch.nn as nn
import math


class Model(nn.Module):
    def __init__(self, layout=1):
        super(Model, self).__init__()
        self.layout = layout

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as key, indices as cos, updates as sin
        query = var
        key = var_scale
        cos = indices
        sin = updates
        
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
    # Case 1: Small/Medium shapes
    # Shape (1, 16, 8, 64) represents:
    # - 1 batch
    # - 16 sequence length 
    # - 8 head
    # - 64 head dimension
    query1 = torch.randn(1, 16, 8, 64, dtype=torch.float32)
    key1 = torch.randn(1, 16, 8, 64, dtype=torch.float32)
    cos1 = torch.randn(1, 16, 8, 64, dtype=torch.float32)
    sin1 = torch.randn(1, 16, 8, 64, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (1, 128, 32, 128) represents:
    # - 1 batch
    # - 128 sequence length 
    # - 32 head
    # - 128 head dimension
    query2 = torch.randn(1, 128, 32, 128, dtype=torch.float32)
    key2 = torch.randn(1, 128, 32, 128, dtype=torch.float32)
    cos2 = torch.randn(1, 128, 32, 128, dtype=torch.float32)
    sin2 = torch.randn(1, 128, 32, 128, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (1, 512, 64, 256) represents:
    # - 1 batch
    # - 512 sequence length 
    # - 64 head
    # - 256 head dimension
    query3 = torch.randn(1, 512, 64, 256, dtype=torch.float32)
    key3 = torch.randn(1, 512, 64, 256, dtype=torch.float32)
    cos3 = torch.randn(1, 512, 64, 256, dtype=torch.float32)
    sin3 = torch.randn(1, 512, 64, 256, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (1, 25, 13, 96) represents:
    # - 1 batch
    # - 25 sequence length 
    # - 13 head
    # - 96 head dimension
    query4 = torch.randn(1, 25, 13, 96, dtype=torch.float32)
    key4 = torch.randn(1, 25, 13, 96, dtype=torch.float32)
    cos4 = torch.randn(1, 25, 13, 96, dtype=torch.float32)
    sin4 = torch.randn(1, 25, 13, 96, dtype=torch.float32)
    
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