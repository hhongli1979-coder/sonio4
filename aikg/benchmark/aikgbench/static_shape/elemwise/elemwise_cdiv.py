import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, dividend, divisor):
        # torch.div(input, other, *, rounding_mode='trunc', out=None)
        # Performs division with truncation towards zero.
        # This is equivalent to C-style integer division.
        # This operation is commonly used in neural networks for:
        # - Implementing ceiling division operations
        # - Calculating grid dimensions in CUDA kernels
        # - Mathematical transformations that require integer division
        return torch.div(dividend, divisor, rounding_mode='trunc')


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    dividend = torch.randn(1024, 4096, dtype=torch.float32)
    divisor = torch.randn(1024, 4096, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    return [dividend, divisor]


def get_init_inputs():
    # No parameters needed for cdiv
    return []