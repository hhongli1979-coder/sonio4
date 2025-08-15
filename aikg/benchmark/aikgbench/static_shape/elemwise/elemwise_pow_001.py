import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.pow(input, exponent, *, out=None)
        # Takes the power of each element in input with exponent and returns a tensor with the result.
        # This is a power operation with exponent=2.0 (squaring).
        # Power operations are commonly used in neural networks for:
        # - Implementing polynomial activation functions
        # - Computing distance metrics
        # - Mathematical transformations in specialized layers
        return torch.pow(var, var_scale)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inp1 = torch.randn(1024, 4096, dtype=torch.float32)
    inp2 = torch.full((1024, 4096), 2.0, dtype=torch.float32)  # Squaring operation
    return [inp1, inp2]


def get_init_inputs():
    # No parameters needed for pow
    # Extract params
    return []