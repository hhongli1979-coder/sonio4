import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.max(input, dim, keepdim=False)
        # Returns a namedtuple (values, indices) where values is the maximum value of each row
        # of the input tensor in the given dimension dim, and indices is the index location of
        # each maximum value found.
        # This operation is commonly used in neural networks for:
        # - Max pooling in convolutional networks
        # - Finding the most activated neuron in a layer
        # - Attention mechanisms in transformers
        # - Gating mechanisms in mixture-of-experts models
        return torch.max(var, dim=self.dim)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (512, 4) represents a batch of 512 samples with 4 features each
    # This is typical in expert routing scenarios
    inputs = torch.randn(512, 4, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # Specific dim value for reduction
    # Extract params  # Reduce along second dimension (features dimension)
    return [1]