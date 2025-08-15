import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dim=1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var):
        # torch.unsqueeze(input, dim, out=None)
        # Returns a new tensor with a dimension of size one inserted at the specified position.
        # This operation is commonly used in neural networks for:
        # - Adding dimensions to tensors for compatibility with other operations
        # - Preparing tensors for broadcasting
        # - Implementing certain operations that require specific dimensions
        return torch.unsqueeze(var, dim=self.dim)

def get_inputs_dyn_list():
    # Unsqueeze variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (64, 512) (non-aligned)
    var1 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 2: Small tensor size (64, 512) (aligned)
    var2 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 3: Medium tensor size (128, 1024) (non-aligned)
    var3 = torch.randn(128, 1024, dtype=torch.float32)
    
    # Case 4: Medium tensor size (128, 1024) (aligned)
    var4 = torch.randn(128, 1024, dtype=torch.float32)
    
    # Case 5: Large tensor size (256, 2048) (non-aligned)
    var5 = torch.randn(256, 2048, dtype=torch.float32)
    
    # Case 6: Large tensor size (256, 2048) (aligned)
    var6 = torch.randn(256, 2048, dtype=torch.float32)
    
    # Case 7: Very large tensor size (512, 4096) (non-aligned)
    var7 = torch.randn(512, 4096, dtype=torch.float32)
    
    # Case 8: Very large tensor size (512, 4096) (aligned)
    var8 = torch.randn(512, 4096, dtype=torch.float32)
    
    # Case 9: Extreme tensor size (1024, 8192) (non-aligned)
    var9 = torch.randn(1024, 8192, dtype=torch.float32)
    
    # Case 10: Extreme tensor size (1024, 8192) (aligned)
    var10 = torch.randn(1024, 8192, dtype=torch.float32)
    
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
    # Specific dim value for unsqueeze
    dim = 1  # Insert dimension at position 1
    return [dim]