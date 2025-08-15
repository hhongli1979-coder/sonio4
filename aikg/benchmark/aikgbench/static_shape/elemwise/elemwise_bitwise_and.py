import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as second operand
        # torch.bitwise_and(input, other, *, out=None)
        # Computes the element-wise bitwise AND of the given input tensors.
        # Zeros are treated as False and nonzeros are treated as True.
        # This operation is commonly used in neural networks for:
        # - Implementing bit manipulation operations
        # - Creating bit masks
        # - Low-level data processing
        return torch.bitwise_and(var, var_scale)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inp1 = torch.randint(0, 256, (1024, 4096), dtype=torch.int32)
    inp2 = torch.randint(0, 256, (1024, 4096), dtype=torch.int32)
    return [inp1, inp2]


def get_init_inputs():
    # No parameters needed for bitwise_and
    # Extract params
    return []