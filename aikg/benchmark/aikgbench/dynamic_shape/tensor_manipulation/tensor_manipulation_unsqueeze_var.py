import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.unsqueeze(input, dim, out=None)
        # Returns a new tensor with a dimension of size one inserted at the specified position.
        # This operation is commonly used in neural networks for:
        # - Adding dimensions to tensors for compatibility
        # - Preparing tensors for broadcasting
        # - Implementing certain operations that require specific dimensions
        return torch.unsqueeze(var, -1)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    # Unsqueezing adds a new dimension at the end to get (256, 1024, 1)
    inputs1 = torch.randn(256, 1024, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # Unsqueezing adds a new dimension at the end to get (1024, 4096, 1)
    inputs2 = torch.randn(1024, 4096, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    # Unsqueezing adds a new dimension at the end to get (2048, 8192, 1)
    inputs3 = torch.randn(2048, 8192, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    # Unsqueezing adds a new dimension at the end to get (125, 3072, 1)
    inputs4 = torch.randn(125, 3072, dtype=torch.float32)
    
    return [
        [inputs1],  # Case 1 inputs
        [inputs2],  # Case 2 inputs
        [inputs3],  # Case 3 inputs
        [inputs4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for unsqueeze
    # Extract params
    return []