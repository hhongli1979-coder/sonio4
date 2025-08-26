import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.squeeze(input, dim=None, out=None)
        # Returns a tensor with all the dimensions of input of size 1 removed.
        # This operation is commonly used in neural networks for:
        # - Removing unnecessary dimensions
        # - Cleaning up tensor shapes after operations
        # - Ensuring compatibility with other operations
        return torch.squeeze(var)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024, 1) represents a tensor with an extra dimension of size 1
    # Squeezing removes the last dimension to get (256, 1024)
    inputs1 = torch.randn(256, 1024, 1, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096, 1) represents a tensor with an extra dimension of size 1
    # Squeezing removes the last dimension to get (1024, 4096)
    inputs2 = torch.randn(1024, 4096, 1, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (2048, 8192, 1) represents a tensor with an extra dimension of size 1
    # Squeezing removes the last dimension to get (2048, 8192)
    inputs3 = torch.randn(2048, 8192, 1, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072, 1) represents a tensor with an extra dimension of size 1
    # Squeezing removes the last dimension to get (125, 3072)
    inputs4 = torch.randn(125, 3072, 1, dtype=torch.float32)
    
    return [
        [inputs1],  # Case 1 inputs
        [inputs2],  # Case 2 inputs
        [inputs3],  # Case 3 inputs
        [inputs4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for squeeze
    # Extract params
    return []