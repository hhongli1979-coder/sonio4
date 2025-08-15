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


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096, 1) represents a tensor with an extra dimension of size 1
    # Squeezing removes the last dimension to get (1024, 4096)
    inputs = torch.randn(1024, 4096, 1, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # No parameters needed for squeeze
    # Extract params
    return []