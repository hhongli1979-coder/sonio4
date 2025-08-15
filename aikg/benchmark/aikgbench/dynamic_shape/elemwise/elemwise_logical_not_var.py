import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.logical_not(input, *, out=None)
        # Computes the element-wise logical NOT of the given input tensor.
        # Zeros are treated as False and nonzeros are treated as True.
        # This operation is commonly used in neural networks for:
        # - Inverting boolean masks
        # - Implementing negation of conditions
        # - Creating complementary masks
        return torch.logical_not(var)


def get_inputs_dyn_list():
    # Element-wise logical NOT variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inputs1 = torch.randint(0, 2, (15, 15), dtype=torch.bool)
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inputs2 = torch.randint(0, 2, (31, 31), dtype=torch.bool)
    
    # Case 3: Small tensor size 32x32 (aligned)
    inputs3 = torch.randint(0, 2, (32, 32), dtype=torch.bool)
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inputs4 = torch.randint(0, 2, (127, 127), dtype=torch.bool)
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inputs5 = torch.randint(0, 2, (128, 128), dtype=torch.bool)
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inputs6 = torch.randint(0, 2, (511, 511), dtype=torch.bool)
    
    # Case 7: Large tensor size 512x512 (aligned)
    inputs7 = torch.randint(0, 2, (512, 512), dtype=torch.bool)
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inputs8 = torch.randint(0, 2, (1023, 1023), dtype=torch.bool)
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inputs9 = torch.randint(0, 2, (1024, 1024), dtype=torch.bool)
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inputs10 = torch.randint(0, 2, (4095, 4095), dtype=torch.bool)
    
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
    # No parameters needed for logical_not
    return []