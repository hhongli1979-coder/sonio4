import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Exponential activation function operation.
    This operation is commonly used in neural networks for:
    - Activation function that computes element-wise exponential
    - Used in some probabilistic models and attention mechanisms
    - Maps input values to positive outputs
    
    Formula: output = exp(input)
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Exponential activation function applied to var
        # var_scale, indices, updates, and smooth_scales are not used in this operation
        result = torch.exp(var)
        return result

def get_inputs_dyn_list():
    # Exponential activation variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15x15 (non-aligned)
    var1 = torch.randn(15, 15, 15, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale1 = torch.randn(15, 15, 15, dtype=torch.float32)
    indices1 = torch.randint(0, 10, (15, 15, 10), dtype=torch.int64)
    updates1 = torch.randn(15, 15, 15, dtype=torch.float32)
    smooth_scales1 = torch.randn(15, 15, 15, dtype=torch.float32)
    
    # Case 2: Small tensor size 31x31x31 (non-aligned)
    var2 = torch.randn(31, 31, 31, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale2 = torch.randn(31, 31, 31, dtype=torch.float32)
    indices2 = torch.randint(0, 10, (31, 31, 10), dtype=torch.int64)
    updates2 = torch.randn(31, 31, 31, dtype=torch.float32)
    smooth_scales2 = torch.randn(31, 31, 31, dtype=torch.float32)
    
    # Case 3: Small tensor size 32x32x32 (aligned)
    var3 = torch.randn(32, 32, 32, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale3 = torch.randn(32, 32, 32, dtype=torch.float32)
    indices3 = torch.randint(0, 10, (32, 32, 10), dtype=torch.int64)
    updates3 = torch.randn(32, 32, 32, dtype=torch.float32)
    smooth_scales3 = torch.randn(32, 32, 32, dtype=torch.float32)
    
    # Case 4: Medium tensor size 63x63x63 (non-aligned)
    var4 = torch.randn(63, 63, 63, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale4 = torch.randn(63, 63, 63, dtype=torch.float32)
    indices4 = torch.randint(0, 10, (63, 63, 10), dtype=torch.int64)
    updates4 = torch.randn(63, 63, 63, dtype=torch.float32)
    smooth_scales4 = torch.randn(63, 63, 63, dtype=torch.float32)
    
    # Case 5: Medium tensor size 64x64x64 (aligned)
    var5 = torch.randn(64, 64, 64, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale5 = torch.randn(64, 64, 64, dtype=torch.float32)
    indices5 = torch.randint(0, 10, (64, 64, 10), dtype=torch.int64)
    updates5 = torch.randn(64, 64, 64, dtype=torch.float32)
    smooth_scales5 = torch.randn(64, 64, 64, dtype=torch.float32)
    
    # Case 6: Large tensor size 127x127x127 (non-aligned)
    var6 = torch.randn(127, 127, 127, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale6 = torch.randn(127, 127, 127, dtype=torch.float32)
    indices6 = torch.randint(0, 10, (127, 127, 10), dtype=torch.int64)
    updates6 = torch.randn(127, 127, 127, dtype=torch.float32)
    smooth_scales6 = torch.randn(127, 127, 127, dtype=torch.float32)
    
    # Case 7: Large tensor size 128x128x128 (aligned)
    var7 = torch.randn(128, 128, 128, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale7 = torch.randn(128, 128, 128, dtype=torch.float32)
    indices7 = torch.randint(0, 10, (128, 128, 10), dtype=torch.int64)
    updates7 = torch.randn(128, 128, 128, dtype=torch.float32)
    smooth_scales7 = torch.randn(128, 128, 128, dtype=torch.float32)
    
    # Case 8: Very large tensor size 255x255x255 (non-aligned)
    var8 = torch.randn(255, 255, 255, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale8 = torch.randn(255, 255, 255, dtype=torch.float32)
    indices8 = torch.randint(0, 10, (255, 255, 10), dtype=torch.int64)
    updates8 = torch.randn(255, 255, 255, dtype=torch.float32)
    smooth_scales8 = torch.randn(255, 255, 255, dtype=torch.float32)
    
    # Case 9: Very large tensor size 256x256x256 (aligned)
    var9 = torch.randn(256, 256, 256, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale9 = torch.randn(256, 256, 256, dtype=torch.float32)
    indices9 = torch.randint(0, 10, (256, 256, 10), dtype=torch.int64)
    updates9 = torch.randn(256, 256, 256, dtype=torch.float32)
    smooth_scales9 = torch.randn(256, 256, 256, dtype=torch.float32)
    
    # Case 10: Extreme tensor size 511x511x511 (non-aligned)
    var10 = torch.randn(511, 511, 511, dtype=torch.float32) * 0.1  # Scale down to prevent overflow
    var_scale10 = torch.randn(511, 511, 511, dtype=torch.float32)
    indices10 = torch.randint(0, 10, (511, 511, 10), dtype=torch.int64)
    updates10 = torch.randn(511, 511, 511, dtype=torch.float32)
    smooth_scales10 = torch.randn(511, 511, 511, dtype=torch.float32)
    
    return [
        [var1, var_scale1, indices1, updates1, smooth_scales1],
        [var2, var_scale2, indices2, updates2, smooth_scales2],
        [var3, var_scale3, indices3, updates3, smooth_scales3],
        [var4, var_scale4, indices4, updates4, smooth_scales4],
        [var5, var_scale5, indices5, updates5, smooth_scales5],
        [var6, var_scale6, indices6, updates6, smooth_scales6],
        [var7, var_scale7, indices7, updates7, smooth_scales7],
        [var8, var_scale8, indices8, updates8, smooth_scales8],
        [var9, var_scale9, indices9, updates9, smooth_scales9],
        [var10, var_scale10, indices10, updates10, smooth_scales10]
    ]

def get_init_inputs():
    # No parameters for Exponential activation operation
    return []