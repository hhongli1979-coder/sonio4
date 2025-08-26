import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.stack(tensors, dim=0, *, out=None)
        # Concatenates a sequence of tensors along a new dimension.
        # This operation is commonly used in neural networks for:
        # - Combining multiple feature maps into a new dimension
        # - Creating batch dimensions
        # - Implementing certain attention mechanisms
        return torch.stack([var, var_scale], dim=0)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    # Two tensors are stacked along a new dimension to get (2, 256, 1024)
    inp1_1 = torch.randn(256, 1024, dtype=torch.float32)
    inp2_1 = torch.randn(256, 1024, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # Two tensors are stacked along a new dimension to get (2, 1024, 4096)
    inp1_2 = torch.randn(1024, 4096, dtype=torch.float32)
    inp2_2 = torch.randn(1024, 4096, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    # Two tensors are stacked along a new dimension to get (2, 2048, 8192)
    inp1_3 = torch.randn(2048, 8192, dtype=torch.float32)
    inp2_3 = torch.randn(2048, 8192, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    # Two tensors are stacked along a new dimension to get (2, 125, 3072)
    inp1_4 = torch.randn(125, 3072, dtype=torch.float32)
    inp2_4 = torch.randn(125, 3072, dtype=torch.float32)
    
    return [
        [inp1_1, inp2_1],  # Case 1 inputs
        [inp1_2, inp2_2],  # Case 2 inputs
        [inp1_3, inp2_3],  # Case 3 inputs
        [inp1_4, inp2_4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for stack
    # Extract params
    return []