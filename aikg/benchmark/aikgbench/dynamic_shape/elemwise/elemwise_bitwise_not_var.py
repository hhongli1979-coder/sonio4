import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.bitwise_not(input, *, out=None)
        # Computes the element-wise bitwise NOT of the given input tensor.
        # This operation is commonly used in neural networks for:
        # - Implementing bit manipulation operations
        # - Creating bit masks
        # - Low-level data processing
        return torch.bitwise_not(var)


def get_inputs_dyn_list():
    # Element-wise bitwise NOT variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inputs1 = torch.randint(0, 256, (15, 15), dtype=torch.int32)
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inputs2 = torch.randint(0, 256, (31, 31), dtype=torch.int32)
    
    # Case 3: Small tensor size 32x32 (aligned)
    inputs3 = torch.randint(0, 256, (32, 32), dtype=torch.int32)
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inputs4 = torch.randint(0, 256, (127, 127), dtype=torch.int32)
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inputs5 = torch.randint(0, 256, (128, 128), dtype=torch.int32)
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inputs6 = torch.randint(0, 256, (511, 511), dtype=torch.int32)
    
    # Case 7: Large tensor size 512x512 (aligned)
    inputs7 = torch.randint(0, 256, (512, 512), dtype=torch.int32)
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inputs8 = torch.randint(0, 256, (1023, 1023), dtype=torch.int32)
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inputs9 = torch.randint(0, 256, (1024, 1024), dtype=torch.int32)
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inputs10 = torch.randint(0, 256, (4095, 4095), dtype=torch.int32)
    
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
    # No parameters needed for bitwise_not
    return []