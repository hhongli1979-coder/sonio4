import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as second operand for comparison
        # torch.where(condition, input, other, *, out=None)
        # Return a tensor of elements selected from either input or other, depending on condition.
        # This operation is commonly used in neural networks for:
        # - Implementing masking operations
        # - Creating conditional updates
        # - Combining tensors based on a condition
        condition = var < var_scale
        return torch.where(condition, var, var_scale)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inp1 = torch.randn(1024, 4096, dtype=torch.float32)
    inp2 = torch.randn(1024, 4096, dtype=torch.float32)
    return [inp1, inp2]


def get_init_inputs():
    # No parameters needed for where
    # Extract params
    return []