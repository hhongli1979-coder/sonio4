import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, size, dtype=None, device=None):
        # torch.ones(size, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False)
        # Returns a tensor filled with the scalar value 1, with the shape defined by the variable argument size.
        # This is commonly used for initializing weight tensors or creating placeholder tensors in neural networks.
        return torch.ones(size, dtype=dtype, device=device)


def get_inputs():
    # Batch size: 1024 (divisible by 16)
    # Hidden dimension: 4096
    size = (1024, 4096)
    dtype = torch.float32
    device = torch.device('cpu')  # Using CPU device for simplicity
    return [size, dtype, device]


def get_init_inputs():
    # No parameters needed for ones
    return []