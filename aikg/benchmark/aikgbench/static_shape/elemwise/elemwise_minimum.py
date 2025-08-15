import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.minimum(input, other, *, out=None)
        # Computes the element-wise minimum of input and other.
        # This operation is commonly used in neural networks for:
        # - Clamping values to a maximum threshold
        # - Implementing certain activation functions
        # - Combining feature maps with element-wise minimum
        return torch.minimum(var, var_scale)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inp1 = torch.randn(1024, 4096, dtype=torch.float32)
    inp2 = torch.randn(1024, 4096, dtype=torch.float32)
    return [inp1, inp2]


def get_init_inputs():
    # No parameters needed for minimum
    # Extract params
    return []