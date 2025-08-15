import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.min(input, dim, keepdim=False)
        # Returns a namedtuple (values, indices) where values is the minimum value of each row
        # of the input tensor in the given dimension dim, and indices is the index location of
        # each minimum value found.
        # This operation is commonly used in neural networks for:
        # - Finding the least activated neuron in a layer
        # - Implementing min-pooling operations
        # - Computing robust statistics in normalization layers
        return torch.min(var, self.dim)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # Specific dim value for reduction
    # Extract params  # Reduce along second dimension (features dimension)
    return [1]