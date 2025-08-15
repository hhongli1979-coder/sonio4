import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.bitwise_not(input, *, out=None)
        # Computes the element-wise bitwise NOT of the given input tensor.
        # This operation is commonly used in neural networks for:
        # - Implementing bit manipulation operations
        # - Creating bit masks
        # - Low-level data processing
        return torch.bitwise_not(var)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randint(0, 256, (1024, 4096), dtype=torch.int32)
    return [inputs]


def get_init_inputs():
    # No parameters needed for bitwise_not
    # Extract params
    return []