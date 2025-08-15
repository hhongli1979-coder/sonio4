import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.logical_and(input, other, *, out=None)
        # Computes the element-wise logical AND of the given input tensors.
        # Zeros are treated as False and nonzeros are treated as True.
        # This operation is commonly used in neural networks for:
        # - Combining multiple boolean masks
        # - Implementing complex conditional logic
        # - Creating intersection of conditions
        return torch.logical_and(var, var_scale)


def get_inputs_dyn_list():
    # Element-wise logical AND variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inp1_1 = torch.randint(0, 2, (15, 15), dtype=torch.bool)
    inp2_1 = torch.randint(0, 2, (15, 15), dtype=torch.bool)
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inp1_2 = torch.randint(0, 2, (31, 31), dtype=torch.bool)
    inp2_2 = torch.randint(0, 2, (31, 31), dtype=torch.bool)
    
    # Case 3: Small tensor size 32x32 (aligned)
    inp1_3 = torch.randint(0, 2, (32, 32), dtype=torch.bool)
    inp2_3 = torch.randint(0, 2, (32, 32), dtype=torch.bool)
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inp1_4 = torch.randint(0, 2, (127, 127), dtype=torch.bool)
    inp2_4 = torch.randint(0, 2, (127, 127), dtype=torch.bool)
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inp1_5 = torch.randint(0, 2, (128, 128), dtype=torch.bool)
    inp2_5 = torch.randint(0, 2, (128, 128), dtype=torch.bool)
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inp1_6 = torch.randint(0, 2, (511, 511), dtype=torch.bool)
    inp2_6 = torch.randint(0, 2, (511, 511), dtype=torch.bool)
    
    # Case 7: Large tensor size 512x512 (aligned)
    inp1_7 = torch.randint(0, 2, (512, 512), dtype=torch.bool)
    inp2_7 = torch.randint(0, 2, (512, 512), dtype=torch.bool)
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inp1_8 = torch.randint(0, 2, (1023, 1023), dtype=torch.bool)
    inp2_8 = torch.randint(0, 2, (1023, 1023), dtype=torch.bool)
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inp1_9 = torch.randint(0, 2, (1024, 1024), dtype=torch.bool)
    inp2_9 = torch.randint(0, 2, (1024, 1024), dtype=torch.bool)
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inp1_10 = torch.randint(0, 2, (4095, 4095), dtype=torch.bool)
    inp2_10 = torch.randint(0, 2, (4095, 4095), dtype=torch.bool)
    
    return [
        [inp1_1, inp2_1],
        [inp1_2, inp2_2],
        [inp1_3, inp2_3],
        [inp1_4, inp2_4],
        [inp1_5, inp2_5],
        [inp1_6, inp2_6],
        [inp1_7, inp2_7],
        [inp1_8, inp2_8],
        [inp1_9, inp2_9],
        [inp1_10, inp2_10]
    ]


def get_init_inputs():
    # No parameters needed for logical_and
    return []