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

def get_inputs():
    # Using shapes that are representative of large model computations in transformer models
    # Shape (1, 1, 1, 128) represents:
    # - 1 batch
    # - 1 sequence length 
    # - 1 head
    # - 128 head dimension
    query = torch.randn(1, 1, 1, 128, dtype=torch.float32)
    key = torch.randn(1, 1, 1, 128, dtype=torch.float32)
    cos = torch.randn(1, 1, 1, 128, dtype=torch.float32)
    sin = torch.randn(1, 1, 1, 128, dtype=torch.float32)
    return [query, key, cos, sin]

def get_init_inputs():
    # Parameters for apply_rotary_pos_emb
    params = {
        'layout': 1  # Layout parameter
    }
    return []