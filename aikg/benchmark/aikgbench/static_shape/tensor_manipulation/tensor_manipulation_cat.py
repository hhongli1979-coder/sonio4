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


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 2048) represents half of a typical feature dimension
    # Two tensors are concatenated along the feature dimension to get (1024, 4096)
    inp1 = torch.randn(1024, 2048, dtype=torch.float32)
    inp2 = torch.randn(1024, 2048, dtype=torch.float32)
    return [inp1, inp2]


def get_init_inputs():
    # No parameters needed for cat
    # Extract params
    return []