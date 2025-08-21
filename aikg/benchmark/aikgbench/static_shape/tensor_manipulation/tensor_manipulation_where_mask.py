import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, tensor1, tensor2):
        # torch.where(condition, input, other, *, out=None)
        # Return a tensor of elements selected from either input or other, depending on condition.
        # This operation is commonly used in neural networks for:
        # - Implementing masking operations
        # - Creating conditional updates
        # - Combining tensors based on a condition
        condition = tensor1 < tensor2
        return torch.where(condition, tensor1, tensor2)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    tensor1 = torch.randn(1024, 4096, dtype=torch.float32)
    tensor2 = torch.randn(1024, 4096, dtype=torch.float32)
    return [tensor1, tensor2]


def get_init_inputs():
    # No parameters needed for where
    return []