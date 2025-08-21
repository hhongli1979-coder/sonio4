import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input1, input2, input3):
        # torch.where(condition, input, other, *, out=None)
        # Return a tensor of elements selected from either input or other, depending on condition.
        # This operation is commonly used in neural networks for:
        # - Implementing conditional operations
        # - Creating masks for selective updates
        # - Combining tensors based on a condition
        condition = input1 < input2
        return torch.where(condition, input1, input3)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    input1 = torch.randn(1024, 4096, dtype=torch.float32)
    input2 = torch.randn(1024, 4096, dtype=torch.float32)
    input3 = torch.ones(1024, 4096, dtype=torch.float32)  # Using ones as the third operand
    return [input1, input2, input3]


def get_init_inputs():
    # No parameters needed for where
    return []