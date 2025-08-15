import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as second operand
        # torch.bitwise_and(input, other, *, out=None)
        # Computes the element-wise bitwise AND of the given input tensors.
        # Zeros are treated as False and nonzeros are treated as True.
        # This operation is commonly used in neural networks for:
        # - Implementing bit manipulation operations
        # - Creating bit masks
        # - Low-level data processing
        return torch.bitwise_and(var, var_scale)


def get_inputs_dyn_list():
    # Element-wise bitwise AND variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inp1_1 = torch.randint(0, 256, (15, 15), dtype=torch.int32)
    inp2_1 = torch.randint(0, 256, (15, 15), dtype=torch.int32)
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inp1_2 = torch.randint(0, 256, (31, 31), dtype=torch.int32)
    inp2_2 = torch.randint(0, 256, (31, 31), dtype=torch.int32)
    
    # Case 3: Small tensor size 32x32 (aligned)
    inp1_3 = torch.randint(0, 256, (32, 32), dtype=torch.int32)
    inp2_3 = torch.randint(0, 256, (32, 32), dtype=torch.int32)
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inp1_4 = torch.randint(0, 256, (127, 127), dtype=torch.int32)
    inp2_4 = torch.randint(0, 256, (127, 127), dtype=torch.int32)
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inp1_5 = torch.randint(0, 256, (128, 128), dtype=torch.int32)
    inp2_5 = torch.randint(0, 256, (128, 128), dtype=torch.int32)
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inp1_6 = torch.randint(0, 256, (511, 511), dtype=torch.int32)
    inp2_6 = torch.randint(0, 256, (511, 511), dtype=torch.int32)
    
    # Case 7: Large tensor size 512x512 (aligned)
    inp1_7 = torch.randint(0, 256, (512, 512), dtype=torch.int32)
    inp2_7 = torch.randint(0, 256, (512, 512), dtype=torch.int32)
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inp1_8 = torch.randint(0, 256, (1023, 1023), dtype=torch.int32)
    inp2_8 = torch.randint(0, 256, (1023, 1023), dtype=torch.int32)
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inp1_9 = torch.randint(0, 256, (1024, 1024), dtype=torch.int32)
    inp2_9 = torch.randint(0, 256, (1024, 1024), dtype=torch.int32)
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inp1_10 = torch.randint(0, 256, (4095, 4095), dtype=torch.int32)
    inp2_10 = torch.randint(0, 256, (4095, 4095), dtype=torch.int32)
    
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
    # No parameters needed for bitwise_and
    return []