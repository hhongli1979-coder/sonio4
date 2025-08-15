import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, size, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as fill_value, indices as dtype
        fill_value = var_scale
        dtype = indices
        
        # torch.full(size, fill_value, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False)
        # Returns a tensor of size size filled with fill_value.
        # This is commonly used for initializing tensors with specific values or creating placeholder tensors.
        return torch.full(size, fill_value, dtype=dtype)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    size1 = (256, 1024)
    fill_value1 = 3.1415926  # Using a representative fill value
    dtype1 = torch.float32
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    size2 = (1024, 4096)
    fill_value2 = 3.1415926  # Using a representative fill value
    dtype2 = torch.float32
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    size3 = (2048, 8192)
    fill_value3 = 3.1415926  # Using a representative fill value
    dtype3 = torch.float32
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    size4 = (125, 3072)
    fill_value4 = 3.1415926  # Using a representative fill value
    dtype4 = torch.float32
    
    return [
        [size1, fill_value1, dtype1],  # Case 1 inputs
        [size2, fill_value2, dtype2],  # Case 2 inputs
        [size3, fill_value3, dtype3],  # Case 3 inputs
        [size4, fill_value4, dtype4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for full
    # Extract params
    return []