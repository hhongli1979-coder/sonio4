import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.cat(tensors, dim=0, *, out=None)
        # Concatenates the given sequence of tensors in the given dimension.
        # This operation is commonly used in neural networks for:
        # - Combining feature maps
        # - Merging batch dimensions
        # - Implementing skip connections
        return torch.cat([var, var_scale], dim=-1)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents half of a typical feature dimension
    # Two tensors are concatenated along the feature dimension to get (256, 2048)
    inp1_1 = torch.randn(256, 1024, dtype=torch.float32)
    inp2_1 = torch.randn(256, 1024, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 2048) represents half of a typical feature dimension
    # Two tensors are concatenated along the feature dimension to get (1024, 4096)
    inp1_2 = torch.randn(1024, 2048, dtype=torch.float32)
    inp2_2 = torch.randn(1024, 2048, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (2048, 4096) represents half of a typical feature dimension
    # Two tensors are concatenated along the feature dimension to get (2048, 8192)
    inp1_3 = torch.randn(2048, 4096, dtype=torch.float32)
    inp2_3 = torch.randn(2048, 4096, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 1536) represents half of a typical feature dimension
    # Two tensors are concatenated along the feature dimension to get (125, 3072)
    inp1_4 = torch.randn(125, 1536, dtype=torch.float32)
    inp2_4 = torch.randn(125, 1536, dtype=torch.float32)
    
    return [
        [inp1_1, inp2_1],  # Case 1 inputs
        [inp1_2, inp2_2],  # Case 2 inputs
        [inp1_3, inp2_3],  # Case 3 inputs
        [inp1_4, inp2_4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for cat
    # Extract params
    return []