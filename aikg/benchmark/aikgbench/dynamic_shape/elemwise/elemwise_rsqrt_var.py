import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.rsqrt(input, *, out=None)
        # Returns a new tensor with the reciprocal square root of the elements of input.
        # rsqrt(input) = 1 / sqrt(input)
        # This operation is commonly used in neural networks for:
        # - Normalization operations (e.g., RMS normalization, layer normalization)
        # - Mathematical transformations in specialized layers
        # - Implementing certain activation functions
        return torch.rsqrt(var)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    # Using positive values for rsqrt since sqrt of negative numbers is not defined in reals
    inputs1 = torch.rand(256, 1024, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # Using positive values for rsqrt since sqrt of negative numbers is not defined in reals
    inputs2 = torch.rand(1024, 4096, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    # Using positive values for rsqrt since sqrt of negative numbers is not defined in reals
    inputs3 = torch.rand(2048, 8192, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    # Using positive values for rsqrt since sqrt of negative numbers is not defined in reals
    inputs4 = torch.rand(125, 3072, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    
    return [
        [inputs1],  # Case 1 inputs
        [inputs2],  # Case 2 inputs
        [inputs3],  # Case 3 inputs
        [inputs4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for rsqrt
    # Extract params
    return []