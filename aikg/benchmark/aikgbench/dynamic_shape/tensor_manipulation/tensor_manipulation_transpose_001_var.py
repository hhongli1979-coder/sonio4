import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Transpose operation that transposes the dimensions of the input tensor.
    This operation is commonly used in neural networks for:
    - Changing the order of tensor dimensions
    - Used in various tensor manipulation tasks
    - Converting between different data layouts
    
    Formula: Reorders the dimensions of the input tensor according to the permutation
    """
    def __init__(self, perm=[0, 2, 1]):
        super(Model, self).__init__()
        self.perm = perm

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Transpose operation using var as input
        # var_scale, indices, updates, and smooth_scales are not used in this operation
        
        result = torch.permute(var, self.perm)
        return result

def get_inputs_dyn_list():
    # Transpose variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 32, 64) (non-aligned)
    var1 = torch.randn(4, 32, 64, dtype=torch.float32)
    var_scale1 = torch.randn(4, 64, 32, dtype=torch.float32)
    indices1 = torch.randint(0, 10, (4, 32, 10), dtype=torch.int64)
    updates1 = torch.randn(4, 64, 32, dtype=torch.float32)
    smooth_scales1 = torch.randn(4, 64, 32, dtype=torch.float32)
    
    # Case 2: Small tensor size (4, 32, 64) (aligned)
    var2 = torch.randn(4, 32, 64, dtype=torch.float32)
    var_scale2 = torch.randn(4, 64, 32, dtype=torch.float32)
    indices2 = torch.randint(0, 10, (4, 32, 10), dtype=torch.int64)
    updates2 = torch.randn(4, 64, 32, dtype=torch.float32)
    smooth_scales2 = torch.randn(4, 64, 32, dtype=torch.float32)
    
    # Case 3: Medium tensor size (8, 64, 128) (non-aligned)
    var3 = torch.randn(8, 64, 128, dtype=torch.float32)
    var_scale3 = torch.randn(8, 128, 64, dtype=torch.float32)
    indices3 = torch.randint(0, 10, (8, 64, 10), dtype=torch.int64)
    updates3 = torch.randn(8, 128, 64, dtype=torch.float32)
    smooth_scales3 = torch.randn(8, 128, 64, dtype=torch.float32)
    
    # Case 4: Medium tensor size (8, 64, 128) (aligned)
    var4 = torch.randn(8, 64, 128, dtype=torch.float32)
    var_scale4 = torch.randn(8, 128, 64, dtype=torch.float32)
    indices4 = torch.randint(0, 10, (8, 64, 10), dtype=torch.int64)
    updates4 = torch.randn(8, 128, 64, dtype=torch.float32)
    smooth_scales4 = torch.randn(8, 128, 64, dtype=torch.float32)
    
    # Case 5: Large tensor size (16, 128, 256) (non-aligned)
    var5 = torch.randn(16, 128, 256, dtype=torch.float32)
    var_scale5 = torch.randn(16, 256, 128, dtype=torch.float32)
    indices5 = torch.randint(0, 10, (16, 128, 10), dtype=torch.int64)
    updates5 = torch.randn(16, 256, 128, dtype=torch.float32)
    smooth_scales5 = torch.randn(16, 256, 128, dtype=torch.float32)
    
    return [
        [var1, var_scale1, indices1, updates1, smooth_scales1],
        [var2, var_scale2, indices2, updates2, smooth_scales2],
        [var3, var_scale3, indices3, updates3, smooth_scales3],
        [var4, var_scale4, indices4, updates4, smooth_scales4],
        [var5, var_scale5, indices5, updates5, smooth_scales5]
    ]

def get_init_inputs():
    # Parameters for Transpose operation
    perm = [0, 2, 1]  # Permutation of dimensions
    return [perm]