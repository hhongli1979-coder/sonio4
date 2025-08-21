import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor):
        # torch.zeros_like(input, *, dtype=None, layout=torch.strided, device=None, requires_grad=False, memory_format=torch.preserve_format)
        # Returns a tensor filled with the scalar value 0, with the same size as input.
        # This operation is commonly used in neural networks for:
        # - Creating initialization tensors
        # - Generating constant tensors for operations
        # - Implementing certain mathematical transformations
        return torch.zeros_like(input_tensor)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    input_tensor = torch.randn(1024, 4096, dtype=torch.float32)
    return [input_tensor]


def get_init_inputs():
    # No parameters needed for zeros_like
    return []