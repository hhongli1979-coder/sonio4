import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=1.0):
        super(Model, self).__init__()
        self.alpha = alpha

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as the second operand
        # torch.sub(input, other, *, alpha=1, out=None)
        # Subtracts other from input tensor element-wise.
        # If alpha is specified, other is multiplied by alpha before subtraction.
        # This operation is commonly used in neural networks for:
        # - Computing residuals in ResNet architectures
        # - Implementing certain loss functions
        # - Mathematical transformations in specialized layers
        return torch.sub(var, var_scale, alpha=self.alpha)


def get_inputs_dyn_list():
    # Element-wise subtraction variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inp1_1 = torch.randn(15, 15, dtype=torch.float32)
    inp2_1 = torch.randn(15, 15, dtype=torch.float32)
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inp1_2 = torch.randn(31, 31, dtype=torch.float32)
    inp2_2 = torch.randn(31, 31, dtype=torch.float32)
    
    # Case 3: Small tensor size 32x32 (aligned)
    inp1_3 = torch.randn(32, 32, dtype=torch.float32)
    inp2_3 = torch.randn(32, 32, dtype=torch.float32)
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inp1_4 = torch.randn(127, 127, dtype=torch.float32)
    inp2_4 = torch.randn(127, 127, dtype=torch.float32)
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inp1_5 = torch.randn(128, 128, dtype=torch.float32)
    inp2_5 = torch.randn(128, 128, dtype=torch.float32)
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inp1_6 = torch.randn(511, 511, dtype=torch.float32)
    inp2_6 = torch.randn(511, 511, dtype=torch.float32)
    
    # Case 7: Large tensor size 512x512 (aligned)
    inp1_7 = torch.randn(512, 512, dtype=torch.float32)
    inp2_7 = torch.randn(512, 512, dtype=torch.float32)
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inp1_8 = torch.randn(1023, 1023, dtype=torch.float32)
    inp2_8 = torch.randn(1023, 1023, dtype=torch.float32)
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inp1_9 = torch.randn(1024, 1024, dtype=torch.float32)
    inp2_9 = torch.randn(1024, 1024, dtype=torch.float32)
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inp1_10 = torch.randn(4095, 4095, dtype=torch.float32)
    inp2_10 = torch.randn(4095, 4095, dtype=torch.float32)
    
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
    # Fixed parameters for sub
    alpha = 2.0  # Multiplier for the second operand
    return [alpha]