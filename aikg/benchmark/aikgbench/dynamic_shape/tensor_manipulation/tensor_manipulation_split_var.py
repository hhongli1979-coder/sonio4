import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, split_size=None, dim=None):
        super(Model, self).__init__()
        self.split_size = split_size
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.split(tensor, split_size_or_sections, dim=0)
        # Splits the tensor into chunks. Each chunk is a view of the original tensor.
        # This operation is commonly used in neural networks for:
        # - Dividing feature maps into multiple parts
        # - Implementing parallel processing paths
        # - Splitting tensors for different heads in multi-head attention
        return torch.split(var, self.split_size, dim=self.dim)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    # Splitting along dimension 1 with split_size 512 gives us two chunks of (256, 512)
    inputs1 = torch.randn(256, 1024, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # Splitting along dimension 1 with split_size 2048 gives us two chunks of (1024, 2048)
    inputs2 = torch.randn(1024, 4096, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    # Splitting along dimension 1 with split_size 4096 gives us two chunks of (2048, 4096)
    inputs3 = torch.randn(2048, 8192, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    # Splitting along dimension 1 with split_size 1536 gives us two chunks of (125, 1536)
    inputs4 = torch.randn(125, 3072, dtype=torch.float32)
    
    return [
        [inputs1],  # Case 1 inputs
        [inputs2],  # Case 2 inputs
        [inputs3],  # Case 3 inputs
        [inputs4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Parameters for split
    split_size = 2048  # Size of each chunk (will be adjusted for different cases)
    dim = 1            # Dimension along which to split
    return [split_size, dim]