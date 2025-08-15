import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.pow(input, exponent, *, out=None)
        # Takes the power of each element in input with exponent and returns a tensor with the result.
        # This is a power operation with exponent=0.5 (square root).
        # Power operations are commonly used in neural networks for:
        # - Implementing polynomial activation functions
        # - Computing distance metrics
        # - Mathematical transformations in specialized layers
        return torch.pow(var, var_scale)


def get_inputs_dyn_list():
    # Element-wise power (square root) variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inp1_1 = torch.rand(15, 15, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_1 = torch.full((15, 15), 0.5, dtype=torch.float32)  # Square root operation
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inp1_2 = torch.rand(31, 31, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_2 = torch.full((31, 31), 0.5, dtype=torch.float32)  # Square root operation
    
    # Case 3: Small tensor size 32x32 (aligned)
    inp1_3 = torch.rand(32, 32, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_3 = torch.full((32, 32), 0.5, dtype=torch.float32)  # Square root operation
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inp1_4 = torch.rand(127, 127, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_4 = torch.full((127, 127), 0.5, dtype=torch.float32)  # Square root operation
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inp1_5 = torch.rand(128, 128, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_5 = torch.full((128, 128), 0.5, dtype=torch.float32)  # Square root operation
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inp1_6 = torch.rand(511, 511, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_6 = torch.full((511, 511), 0.5, dtype=torch.float32)  # Square root operation
    
    # Case 7: Large tensor size 512x512 (aligned)
    inp1_7 = torch.rand(512, 512, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_7 = torch.full((512, 512), 0.5, dtype=torch.float32)  # Square root operation
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inp1_8 = torch.rand(1023, 1023, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_8 = torch.full((1023, 1023), 0.5, dtype=torch.float32)  # Square root operation
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inp1_9 = torch.rand(1024, 1024, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_9 = torch.full((1024, 1024), 0.5, dtype=torch.float32)  # Square root operation
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inp1_10 = torch.rand(4095, 4095, dtype=torch.float32) + 1e-6  # Using positive values for square root
    inp2_10 = torch.full((4095, 4095), 0.5, dtype=torch.float32)  # Square root operation
    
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
    # No parameters needed for pow
    return []