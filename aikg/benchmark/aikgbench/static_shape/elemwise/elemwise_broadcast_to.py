import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.broadcast_to(input, shape)
        # Broadcasts input to the shape shape.
        # This operation is commonly used in neural networks for:
        # - Broadcasting tensors to match dimensions for operations
        # - Expanding tensors for compatibility with other operations
        # - Implementing certain mathematical transformations
        return torch.broadcast_to(var, (1024, 4096))


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1, 4096) represents a tensor that can be broadcasted to (1024, 4096)
    inputs = torch.randn(1, 4096, dtype=torch.float32)
    return [inputs]


def get_init_inputs():
    # No parameters needed for broadcast_to
    # Extract params
    return []