import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.count_nonzero(input, dim=None)
        # Counts the number of non-zero values in the tensor input along the given dim.
        # If no dim is specified, count_nonzero() counts the total number of non-zero values in input.
        # This operation is commonly used in neural networks for:
        # - Sparsity analysis of weight tensors
        # - Computing activation statistics
        # - Implementing sparse operations
        return torch.count_nonzero(var, self.dim)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # Specific dim value for counting
    # Extract params  # Count along second dimension (features dimension)
    return []