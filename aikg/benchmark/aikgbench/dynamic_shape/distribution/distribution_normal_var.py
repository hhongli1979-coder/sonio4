import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, loc, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as scale
        scale = var_scale
        
        # torch.normal(mean, std, *, generator=None, out=None)
        # Returns a tensor of random numbers drawn from separate normal distributions
        # whose mean and standard deviation are given.
        # Normal distribution sampling is commonly used in neural networks for:
        # - Weight initialization
        # - Adding noise for regularization
        # - Variational autoencoders
        # - Generative models
        return torch.normal(loc, scale)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    shape1 = (256, 1024)
    loc1 = torch.full(shape1, fill_value=3.0, dtype=torch.float32)   # Mean values
    scale1 = torch.full(shape1, fill_value=10.0, dtype=torch.float32)  # Standard deviation values
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape2 = (1024, 4096)
    loc2 = torch.full(shape2, fill_value=3.0, dtype=torch.float32)   # Mean values
    scale2 = torch.full(shape2, fill_value=10.0, dtype=torch.float32)  # Standard deviation values
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    shape3 = (2048, 8192)
    loc3 = torch.full(shape3, fill_value=3.0, dtype=torch.float32)   # Mean values
    scale3 = torch.full(shape3, fill_value=10.0, dtype=torch.float32)  # Standard deviation values
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    shape4 = (125, 3072)
    loc4 = torch.full(shape4, fill_value=3.0, dtype=torch.float32)   # Mean values
    scale4 = torch.full(shape4, fill_value=10.0, dtype=torch.float32)  # Standard deviation values
    
    return [
        [loc1, scale1],  # Case 1 inputs
        [loc2, scale2],  # Case 2 inputs
        [loc3, scale3],  # Case 3 inputs
        [loc4, scale4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for normal
    # Extract params
    return []