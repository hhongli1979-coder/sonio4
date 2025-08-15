import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, min_val=None, max_val=None):
        super(Model, self).__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Clamp operation (also known as clip)
        # This operation is commonly used in neural networks for:
        # - Limiting the range of values in tensors
        # - Implementing gradient clipping during training
        # - Normalizing activations to prevent exploding gradients
        
        # Clamp the input tensor values to the specified range
        result = torch.clamp(var, min=self.min_val, max=self.max_val)
        
        return result

def get_inputs_dyn_list():
    # Clamp variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    var1 = torch.randn(15, 15, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    var2 = torch.randn(31, 31, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 3: Small tensor size 32x32 (aligned)
    var3 = torch.randn(32, 32, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    var4 = torch.randn(127, 127, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 5: Medium tensor size 128x128 (aligned)
    var5 = torch.randn(128, 128, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    var6 = torch.randn(511, 511, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 7: Large tensor size 512x512 (aligned)
    var7 = torch.randn(512, 512, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    var8 = torch.randn(1023, 1023, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    var9 = torch.randn(1024, 1024, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    var10 = torch.randn(4095, 4095, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    return [
        [var1],
        [var2],
        [var3],
        [var4],
        [var5],
        [var6],
        [var7],
        [var8],
        [var9],
        [var10]
    ]

def get_init_inputs():
    # Fixed parameters for clamp operation
    min_val = -5.0  # Minimum value to clamp to
    max_val = 5.0   # Maximum value to clamp to
    
    return [min_val, max_val]