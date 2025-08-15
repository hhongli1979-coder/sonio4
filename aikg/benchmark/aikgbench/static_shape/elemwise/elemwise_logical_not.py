import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.logical_not(input, *, out=None)
        # Computes the element-wise logical NOT of the given input tensor.
        # Zeros are treated as False and nonzeros are treated as True.
        # This operation is commonly used in neural networks for:
        # - Inverting boolean masks
        # - Implementing negation of conditions
        # - Creating complementary masks
        return torch.logical_not(var)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randint(0, 2, (1024, 4096), dtype=torch.bool)
    return [inputs]


def get_init_inputs():
    # No parameters needed for logical_not
    # Extract params
    return []