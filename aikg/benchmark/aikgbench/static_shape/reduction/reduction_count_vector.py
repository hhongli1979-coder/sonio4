import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as cmp_val
        cmp_val = var_scale
        # torch.sum(input, dim, keepdim=False, dtype=None)
        # Returns the sum of each row of the input tensor in the given dimension dim.
        # This operation is commonly used in neural networks for:
        # - Counting elements that meet certain conditions
        # - Computing statistics on boolean masks
        # - Implementing custom reduction operations
        condition = (var == cmp_val)
        return torch.sum(condition, dim=self.dim)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float32)
    cmp_val = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    return [inputs, cmp_val]


def get_init_inputs():
    # Specific dim value for reduction
    # Extract params  # Reduce along second dimension (features dimension)
    return []