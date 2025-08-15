import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.floor(input, *, out=None)
        # Returns a new tensor with the floor of the elements of input, the largest integer less than or equal to each element.
        # This operation is commonly used in neural networks for:
        # - Quantization operations
        # - Discretizing continuous values
        # - Mathematical transformations
        return torch.floor(var)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # No parameters needed for floor
    # Extract params
    return []