import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.round(input, *, decimals=0, out=None)
        # Returns a new tensor with each of the elements of input rounded to the closest value with the given number of decimals.
        # This operation is commonly used in neural networks for:
        # - Quantization operations
        # - Rounding values to nearest integers
        # - Mathematical transformations
        return torch.round(var)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # No parameters needed for round
    # Extract params
    return []