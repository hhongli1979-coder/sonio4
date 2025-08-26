import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, size, dtype):
        # torch.ones(size, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False)
        # Returns a tensor filled with the scalar value 1, with the shape defined by the variable argument size.
        # This is commonly used for initializing weight tensors or creating placeholder tensors in neural networks.
        return torch.ones(size, dtype=dtype)


def get_inputs_dyn_list():
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    size1 = (256, 4096)
    dtype1 = torch.float32
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    size2 = (125, 5120)
    dtype2 = torch.float32
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    size3 = (512, 6144)
    dtype3 = torch.float32
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    size4 = (1024, 8192)
    dtype4 = torch.float32
    
    return [
        [size1, dtype1],  # Case 1 inputs
        [size2, dtype2],  # Case 2 inputs
        [size3, dtype3],  # Case 3 inputs
        [size4, dtype4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for ones
    # Extract params
    return []