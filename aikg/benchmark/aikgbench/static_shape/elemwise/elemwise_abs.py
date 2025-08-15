import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.abs(input, *, out=None)
        # Computes the element-wise absolute value of the given input tensor.
        # This operation is commonly used in neural networks for:
        # - Computing L1 loss functions
        # - Implementing certain activation functions
        # - Mathematical transformations in specialized layers
        return torch.abs(var)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # No parameters needed for abs
    # Extract params
    return []