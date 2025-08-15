import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.full_like(input, fill_value, *, dtype=None, layout=torch.strided, device=None, requires_grad=False, memory_format=torch.preserve_format)
        # Returns a tensor with the same size as input filled with fill_value.
        # This operation is commonly used in neural networks for:
        # - Creating initialization tensors with specific values
        # - Generating constant tensors for operations
        # - Implementing certain mathematical transformations
        return torch.full_like(var, 1.0)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # No parameters needed for full_like
    # Extract params
    return []