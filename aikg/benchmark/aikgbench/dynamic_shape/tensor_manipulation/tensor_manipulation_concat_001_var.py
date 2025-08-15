import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Concatenate operation that concatenates tensors along a specified dimension.
    This operation is commonly used in neural networks for:
    - Combining feature maps from different layers
    - Merging outputs from parallel branches
    - Used in architectures like ResNet, Inception, and U-Net
    """
    def __init__(self, dim=1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale):
        # Concatenate var and var_scale along the specified dimension
        result = torch.cat((var, var_scale), dim=self.dim)
        return result

def get_inputs_dyn_list():
    # Concatenate variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 64, 128) (non-aligned)
    var1 = torch.randn(4, 64, 128, dtype=torch.float32)
    var_scale1 = torch.randn(4, 64, 128, dtype=torch.float32)
    
    # Case 2: Small tensor size (4, 64, 128) (aligned)
    var2 = torch.randn(4, 64, 128, dtype=torch.float32)
    var_scale2 = torch.randn(4, 64, 128, dtype=torch.float32)
    
    # Case 3: Medium tensor size (8, 128, 256) (non-aligned)
    var3 = torch.randn(8, 128, 256, dtype=torch.float32)
    var_scale3 = torch.randn(8, 128, 256, dtype=torch.float32)
    
    # Case 4: Medium tensor size (8, 128, 256) (aligned)
    var4 = torch.randn(8, 128, 256, dtype=torch.float32)
    var_scale4 = torch.randn(8, 128, 256, dtype=torch.float32)
    
    # Case 5: Large tensor size (16, 256, 512) (non-aligned)
    var5 = torch.randn(16, 256, 512, dtype=torch.float32)
    var_scale5 = torch.randn(16, 256, 512, dtype=torch.float32)
    
    # Case 6: Large tensor size (16, 256, 512) (aligned)
    var6 = torch.randn(16, 256, 512, dtype=torch.float32)
    var_scale6 = torch.randn(16, 256, 512, dtype=torch.float32)
    
    # Case 7: Very large tensor size (32, 512, 1024) (non-aligned)
    var7 = torch.randn(32, 512, 1024, dtype=torch.float32)
    var_scale7 = torch.randn(32, 512, 1024, dtype=torch.float32)
    
    # Case 8: Very large tensor size (32, 512, 1024) (aligned)
    var8 = torch.randn(32, 512, 1024, dtype=torch.float32)
    var_scale8 = torch.randn(32, 512, 1024, dtype=torch.float32)
    
    return [
        [var1, var_scale1],
        [var2, var_scale2],
        [var3, var_scale3],
        [var4, var_scale4],
        [var5, var_scale5],
        [var6, var_scale6],
        [var7, var_scale7],
        [var8, var_scale8]
    ]

def get_init_inputs():
    # Parameters for Concatenate operation
    dim = 1  # Dimension along which to concatenate
    return [dim]