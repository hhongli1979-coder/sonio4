import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, dividend, divisor):
        # torch.floor_divide(input, other, *, out=None)
        # Computes input divided by other element-wise, rounded down to the nearest integer.
        # This operation is commonly used in neural networks for:
        # - Quantization operations
        # - Discretizing continuous values
        # - Mathematical transformations
        return torch.floor_divide(dividend, divisor)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    dividend = torch.randn(1024, 4096, dtype=torch.float32)
    divisor = torch.randn(1024, 4096, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    return [dividend, divisor]


def get_init_inputs():
    # No parameters needed for floor_divide
    return []