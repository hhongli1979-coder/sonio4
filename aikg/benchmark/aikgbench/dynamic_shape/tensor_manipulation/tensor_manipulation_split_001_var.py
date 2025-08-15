import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Split operation that splits a tensor into chunks along a specified dimension.
    This operation is commonly used in neural networks for:
    - Dividing feature maps for parallel processing
    - Implementing multi-head attention mechanisms
    - Used in architectures that require tensor partitioning
    """
    def __init__(self, split_dim=1, split_num=2):
        super(Model, self).__init__()
        self.split_dim = split_dim
        self.split_num = split_num

    def forward(self, var):
        # Split var into split_num chunks along split_dim
        result = torch.chunk(var, chunks=self.split_num, dim=self.split_dim)
        return result

def get_inputs_dyn_list():
    # Split variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 64, 128) (non-aligned)
    var1 = torch.randn(4, 64, 128, dtype=torch.float32)
    
    # Case 2: Small tensor size (4, 64, 128) (aligned)
    var2 = torch.randn(4, 64, 128, dtype=torch.float32)
    
    # Case 3: Medium tensor size (8, 128, 256) (non-aligned)
    var3 = torch.randn(8, 128, 256, dtype=torch.float32)
    
    # Case 4: Medium tensor size (8, 128, 256) (aligned)
    var4 = torch.randn(8, 128, 256, dtype=torch.float32)
    
    # Case 5: Large tensor size (16, 256, 512) (non-aligned)
    var5 = torch.randn(16, 256, 512, dtype=torch.float32)
    
    # Case 6: Large tensor size (16, 256, 512) (aligned)
    var6 = torch.randn(16, 256, 512, dtype=torch.float32)
    
    # Case 7: Very large tensor size (32, 512, 1024) (non-aligned)
    var7 = torch.randn(32, 512, 1024, dtype=torch.float32)
    
    # Case 8: Very large tensor size (32, 512, 1024) (aligned)
    var8 = torch.randn(32, 512, 1024, dtype=torch.float32)
    
    return [
        [var1],
        [var2],
        [var3],
        [var4],
        [var5],
        [var6],
        [var7],
        [var8]
    ]

def get_init_inputs():
    # Parameters for Split operation
    split_dim = 1   # Dimension along which to split
    split_num = 2    # Number of chunks to create
    return [split_dim, split_num]