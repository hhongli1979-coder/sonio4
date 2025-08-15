import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.randint_like(input, low, high, *, dtype=None, layout=torch.strided, device=None, requires_grad=False, memory_format=torch.preserve_format)
        # Returns a tensor with the same shape as Tensor input filled with random integers generated uniformly.
        # This operation is commonly used in neural networks for:
        # - Generating random indices
        # - Creating random integer tensors for operations
        # - Implementing random sampling operations
        return torch.randint_like(var, 0, 100)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # No parameters needed for randint_like
    # Extract params
    return []