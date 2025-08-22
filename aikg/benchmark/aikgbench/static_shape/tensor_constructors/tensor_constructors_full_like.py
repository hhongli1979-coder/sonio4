import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor):
        # torch.full_like(input, fill_value, *, dtype=None, layout=torch.strided, device=None, requires_grad=False, memory_format=torch.preserve_format)
        # Returns a tensor with the same size as input filled with fill_value.
        # This operation is commonly used in neural networks for:
        # - Creating initialization tensors with specific values
        # - Generating constant tensors for operations
        # - Implementing certain mathematical transformations
        return torch.full_like(input_tensor, 1.0)


def get_inputs():
    # Batch size: 1024 (divisible by 16)
    # Hidden dimension: 4096
    input_tensor = torch.randn(1024, 4096, dtype=torch.float32)
    return [input_tensor]


def get_init_inputs():
    # No parameters needed for full_like
    return []