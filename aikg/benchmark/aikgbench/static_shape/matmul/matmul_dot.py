import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.dot(input, other)
        # Computes the dot product of two 1D tensors.
        # The dot product is calculated as the sum of the element-wise products.
        # This operation is commonly used in neural networks for:
        # - Computing similarity between vectors
        # - Implementing attention mechanisms
        # - Calculating projections in certain layers
        return torch.dot(var, var_scale)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (4096,) represents a single vector with 4096 elements
    inp1 = torch.randn(4096, dtype=torch.float32)
    inp2 = torch.randn(4096, dtype=torch.float32)
    return [inp1, inp2]


def get_init_inputs():
    # No parameters needed for dot product
    # Extract params
    return []