import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.argmin(input, dim, keepdim=False)
        # Returns the indices of the minimum values of all elements in the input tensor
        # or along a dimension if specified.
        # This operation is commonly used in neural networks for:
        # - Finding the least probable token in sequence generation
        # - Implementing specialized selection mechanisms
        # - Computing robust statistics in normalization layers
        return torch.argmin(var, dim=self.dim)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # Specific dim value for reduction
    # Extract params  # Reduce along second dimension (features dimension)
    return []