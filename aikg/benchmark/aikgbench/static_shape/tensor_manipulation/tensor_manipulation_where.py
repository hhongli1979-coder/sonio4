import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor, other_tensor):
        # torch.where(condition, input, other, *, out=None)
        # Return a tensor of elements selected from either input or other, depending on condition.
        # This operation is commonly used in neural networks for:
        # - Implementing conditional operations
        # - Creating masks for selective updates
        # - Combining tensors based on a condition
        condition = input_tensor > 0
        return torch.where(condition, input_tensor, other_tensor)


def get_inputs():
    # Batch size: 1024 (divisible by 16)
    # Hidden dimension: 4096
    input_tensor = torch.randn(1024, 4096, dtype=torch.float32)
    other_tensor = torch.randn(1024, 4096, dtype=torch.float32)
    return [input_tensor, other_tensor]


def get_init_inputs():
    # No parameters needed for where
    return []