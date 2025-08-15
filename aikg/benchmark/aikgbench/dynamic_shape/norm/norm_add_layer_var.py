import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dim=1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # AddLayerNorm operation
        # This operation is commonly used in neural networks for:
        # - Combining residual connections with layer normalization
        # - Used in transformer architectures
        # - Improving training stability and convergence
        
        # Using var_scale as the second tensor to add
        tensor1 = var
        tensor2 = var_scale if var_scale is not None else torch.randn(32, 1024, dtype=torch.float32)
        
        # Perform addition
        added = tensor1 + tensor2
        
        # Apply layer normalization
        result = torch.nn.functional.layer_norm(added, added.shape[1:])
        
        return result

def get_inputs_dyn_list():
    # AddLayerNorm variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (1, 15) (non-aligned)
    var1 = torch.randn(1, 15, dtype=torch.float32)
    var_scale1 = torch.randn(1, 15, dtype=torch.float32)
    
    # Case 2: Small tensor size (1, 31) (non-aligned)
    var2 = torch.randn(1, 31, dtype=torch.float32)
    var_scale2 = torch.randn(1, 31, dtype=torch.float32)
    
    # Case 3: Small tensor size (1, 32) (aligned)
    var3 = torch.randn(1, 32, dtype=torch.float32)
    var_scale3 = torch.randn(1, 32, dtype=torch.float32)
    
    # Case 4: Medium tensor size (4, 63) (non-aligned)
    var4 = torch.randn(4, 63, dtype=torch.float32)
    var_scale4 = torch.randn(4, 63, dtype=torch.float32)
    
    # Case 5: Medium tensor size (4, 64) (aligned)
    var5 = torch.randn(4, 64, dtype=torch.float32)
    var_scale5 = torch.randn(4, 64, dtype=torch.float32)
    
    # Case 6: Large tensor size (8, 127) (non-aligned)
    var6 = torch.randn(8, 127, dtype=torch.float32)
    var_scale6 = torch.randn(8, 127, dtype=torch.float32)
    
    # Case 7: Large tensor size (8, 128) (aligned)
    var7 = torch.randn(8, 128, dtype=torch.float32)
    var_scale7 = torch.randn(8, 128, dtype=torch.float32)
    
    # Case 8: Very large tensor size (16, 255) (non-aligned)
    var8 = torch.randn(16, 255, dtype=torch.float32)
    var_scale8 = torch.randn(16, 255, dtype=torch.float32)
    
    # Case 9: Very large tensor size (16, 256) (aligned)
    var9 = torch.randn(16, 256, dtype=torch.float32)
    var_scale9 = torch.randn(16, 256, dtype=torch.float32)
    
    # Case 10: Extreme tensor size (32, 511) (non-aligned)
    var10 = torch.randn(32, 511, dtype=torch.float32)
    var_scale10 = torch.randn(32, 511, dtype=torch.float32)
    
    return [
        [var1, var_scale1],
        [var2, var_scale2],
        [var3, var_scale3],
        [var4, var_scale4],
        [var5, var_scale5],
        [var6, var_scale6],
        [var7, var_scale7],
        [var8, var_scale8],
        [var9, var_scale9],
        [var10, var_scale10]
    ]

def get_init_inputs():
    # Fixed parameters for AddLayerNorm operation
    dim = 1  # Dimension for layer normalization
    return [dim]