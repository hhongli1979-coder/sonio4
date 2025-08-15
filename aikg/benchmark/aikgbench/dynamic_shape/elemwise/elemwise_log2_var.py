import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.log2(input, *, out=None)
        # Returns a new tensor with the logarithm to the base 2 of the elements of input.
        # This operation is commonly used in neural networks for:
        # - Implementing certain loss functions
        # - Mathematical transformations in specialized layers
        # - Computing information-theoretic quantities (bits)
        return torch.log2(var)


def get_inputs_dyn_list():
    # Element-wise base-2 logarithm variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inputs1 = torch.rand(15, 15, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inputs2 = torch.rand(31, 31, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 3: Small tensor size 32x32 (aligned)
    inputs3 = torch.rand(32, 32, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inputs4 = torch.rand(127, 127, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inputs5 = torch.rand(128, 128, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inputs6 = torch.rand(511, 511, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 7: Large tensor size 512x512 (aligned)
    inputs7 = torch.rand(512, 512, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inputs8 = torch.rand(1023, 1023, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inputs9 = torch.rand(1024, 1024, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inputs10 = torch.rand(4095, 4095, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    return [
        [inputs1],
        [inputs2],
        [inputs3],
        [inputs4],
        [inputs5],
        [inputs6],
        [inputs7],
        [inputs8],
        [inputs9],
        [inputs10]
    ]


def get_init_inputs():
    # No parameters needed for log2
    return []