import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dim=1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale):
        # Gather operation
        # This operation is commonly used in neural networks for:
        # - Collecting values from specific indices
        # - Used in attention mechanisms and embedding lookups
        # - Implementing advanced indexing operations
        
        # Perform gather operation
        result = torch.gather(var, self.dim, var_scale)
        
        return result

def get_inputs_dyn_list():
    # Gather variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (8, 16) (non-aligned)
    var1 = torch.randn(8, 16, dtype=torch.float32)
    var_scale1 = torch.randint(0, 16, (8, 8), dtype=torch.int64)
    
    # Case 2: Small tensor size (8, 16) (aligned)
    var2 = torch.randn(8, 16, dtype=torch.float32)
    var_scale2 = torch.randint(0, 16, (8, 8), dtype=torch.int64)
    
    # Case 3: Medium tensor size (16, 32) (non-aligned)
    var3 = torch.randn(16, 32, dtype=torch.float32)
    var_scale3 = torch.randint(0, 32, (16, 16), dtype=torch.int64)
    
    # Case 4: Medium tensor size (16, 32) (aligned)
    var4 = torch.randn(16, 32, dtype=torch.float32)
    var_scale4 = torch.randint(0, 32, (16, 16), dtype=torch.int64)
    
    # Case 5: Large tensor size (32, 64) (non-aligned)
    var5 = torch.randn(32, 64, dtype=torch.float32)
    var_scale5 = torch.randint(0, 64, (32, 32), dtype=torch.int64)
    
    # Case 6: Large tensor size (32, 64) (aligned)
    var6 = torch.randn(32, 64, dtype=torch.float32)
    var_scale6 = torch.randint(0, 64, (32, 32), dtype=torch.int64)
    
    # Case 7: Very large tensor size (64, 128) (non-aligned)
    var7 = torch.randn(64, 128, dtype=torch.float32)
    var_scale7 = torch.randint(0, 128, (64, 64), dtype=torch.int64)
    
    # Case 8: Very large tensor size (64, 128) (aligned)
    var8 = torch.randn(64, 128, dtype=torch.float32)
    var_scale8 = torch.randint(0, 128, (64, 64), dtype=torch.int64)
    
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
    # Parameters for Gather operation
    dim = 1  # Dimension along which to gather values
    return [dim]