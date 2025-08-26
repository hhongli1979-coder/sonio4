import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor):
        # torch.rsqrt(input, *, out=None)
        # Returns a new tensor with the reciprocal square root of the elements of input.
        # rsqrt(input) = 1 / sqrt(input)
        # This operation is commonly used in neural networks for:
        # - Normalization operations (e.g., RMS normalization, layer normalization)
        # - Mathematical transformations in specialized layers
        # - Implementing certain activation functions
        return torch.rsqrt(input_tensor)


def get_inputs_dyn_list():
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    # Using positive values for rsqrt since sqrt of negative numbers is not defined in reals
    inputs1 = torch.rand(256, 4096, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    # Using positive values for rsqrt since sqrt of negative numbers is not defined in reals
    inputs2 = torch.rand(125, 5120, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    # Using positive values for rsqrt since sqrt of negative numbers is not defined in reals
    inputs3 = torch.rand(512, 6144, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    # Using positive values for rsqrt since sqrt of negative numbers is not defined in reals
    inputs4 = torch.rand(1024, 8192, dtype=torch.float32) + 1e-6  # Adding small value to avoid division by zero
    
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