import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as cmp_val
        cmp_val = var_scale
        # torch.sum(input, dim, keepdim=False, dtype=None)
        # Returns the sum of each row of the input tensor in the given dimension dim.
        # This operation is commonly used in neural networks for:
        # - Counting elements that meet certain conditions
        # - Computing statistics on boolean masks
        # - Implementing custom reduction operations
        condition = (var == cmp_val)
        return torch.sum(condition, dim=self.dim)


def get_inputs_dyn_list():
    # Count vector along dimension 1 variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inputs1 = torch.randn(15, 15, dtype=torch.float32)
    cmp_val1 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inputs2 = torch.randn(31, 31, dtype=torch.float32)
    cmp_val2 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    # Case 3: Small tensor size 32x32 (aligned)
    inputs3 = torch.randn(32, 32, dtype=torch.float32)
    cmp_val3 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inputs4 = torch.randn(127, 127, dtype=torch.float32)
    cmp_val4 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inputs5 = torch.randn(128, 128, dtype=torch.float32)
    cmp_val5 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inputs6 = torch.randn(511, 511, dtype=torch.float32)
    cmp_val6 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    # Case 7: Large tensor size 512x512 (aligned)
    inputs7 = torch.randn(512, 512, dtype=torch.float32)
    cmp_val7 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inputs8 = torch.randn(1023, 1023, dtype=torch.float32)
    cmp_val8 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inputs9 = torch.randn(1024, 1024, dtype=torch.float32)
    cmp_val9 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inputs10 = torch.randn(4095, 4095, dtype=torch.float32)
    cmp_val10 = torch.tensor(0.5, dtype=torch.float32)  # Value to compare against
    
    return [
        [inputs1, cmp_val1],
        [inputs2, cmp_val2],
        [inputs3, cmp_val3],
        [inputs4, cmp_val4],
        [inputs5, cmp_val5],
        [inputs6, cmp_val6],
        [inputs7, cmp_val7],
        [inputs8, cmp_val8],
        [inputs9, cmp_val9],
        [inputs10, cmp_val10]
    ]


def get_init_inputs():
    # Fixed parameters for count vector along dimension 1
    dim = 1  # Reduce along second dimension (features dimension)
    return [dim]