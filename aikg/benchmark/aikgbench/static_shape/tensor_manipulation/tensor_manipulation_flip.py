import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dims=[-1]):
        super(Model, self).__init__()
        self.dims = dims

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.flip(input, dims)
        # Reverse the order of a n-D tensor along given axis in dims.
        # This operation is commonly used in neural networks for:
        # - Reversing sequences in RNNs
        # - Data augmentation techniques
        # - Implementing certain convolution operations
        return torch.flip(var, dims=self.dims)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # Parameters needed for flip
    dims = [-1]  # Flip dimensions
    return [dims]