import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Slice operation that extracts a slice from the input tensor.
    This operation is commonly used in neural networks for:
    - Extracting sub-tensors from larger tensors
    - Used in various tensor manipulation tasks
    - Selecting specific portions of feature maps
    
    Formula: Extract elements from input tensor based on slice parameters
    """
    def __init__(self, start_indices=[0, 0, 0], end_indices=[10, 10, 10], strides=[1, 1, 1]):
        super(Model, self).__init__()
        self.start_indices = start_indices
        self.end_indices = end_indices
        self.strides = strides

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Slice operation using var as input
        # var_scale, indices, updates, and smooth_scales are not used in this operation
        
        # Apply slicing using tensor indexing
        result = var[self.start_indices[0]:self.end_indices[0]:self.strides[0],
                    self.start_indices[1]:self.end_indices[1]:self.strides[1],
                    self.start_indices[2]:self.end_indices[2]:self.strides[2]]
        return result

def get_inputs_dyn_list():
    # Slice variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (8, 32, 32) (non-aligned)
    var1 = torch.randn(8, 32, 32, dtype=torch.float32)
    var_scale1 = torch.randn(8, 32, 32, dtype=torch.float32)
    indices1 = torch.randint(0, 10, (8, 10, 10), dtype=torch.int64)
    updates1 = torch.randn(8, 16, 16, dtype=torch.float32)
    smooth_scales1 = torch.randn(8, 16, 16, dtype=torch.float32)
    
    # Case 2: Small tensor size (8, 32, 32) (aligned)
    var2 = torch.randn(8, 32, 32, dtype=torch.float32)
    var_scale2 = torch.randn(8, 32, 32, dtype=torch.float32)
    indices2 = torch.randint(0, 10, (8, 10, 10), dtype=torch.int64)
    updates2 = torch.randn(8, 16, 16, dtype=torch.float32)
    smooth_scales2 = torch.randn(8, 16, 16, dtype=torch.float32)
    
    # Case 3: Medium tensor size (16, 64, 64) (non-aligned)
    var3 = torch.randn(16, 64, 64, dtype=torch.float32)
    var_scale3 = torch.randn(16, 64, 64, dtype=torch.float32)
    indices3 = torch.randint(0, 10, (16, 10, 10), dtype=torch.int64)
    updates3 = torch.randn(16, 32, 32, dtype=torch.float32)
    smooth_scales3 = torch.randn(16, 32, 32, dtype=torch.float32)
    
    # Case 4: Medium tensor size (16, 64, 64) (aligned)
    var4 = torch.randn(16, 64, 64, dtype=torch.float32)
    var_scale4 = torch.randn(16, 64, 64, dtype=torch.float32)
    indices4 = torch.randint(0, 10, (16, 10, 10), dtype=torch.int64)
    updates4 = torch.randn(16, 32, 32, dtype=torch.float32)
    smooth_scales4 = torch.randn(16, 32, 32, dtype=torch.float32)
    
    # Case 5: Large tensor size (32, 128, 128) (non-aligned)
    var5 = torch.randn(32, 128, 128, dtype=torch.float32)
    var_scale5 = torch.randn(32, 128, 128, dtype=torch.float32)
    indices5 = torch.randint(0, 10, (32, 10, 10), dtype=torch.int64)
    updates5 = torch.randn(32, 64, 64, dtype=torch.float32)
    smooth_scales5 = torch.randn(32, 64, 64, dtype=torch.float32)
    
    return [
        [var1, var_scale1, indices1, updates1, smooth_scales1],
        [var2, var_scale2, indices2, updates2, smooth_scales2],
        [var3, var_scale3, indices3, updates3, smooth_scales3],
        [var4, var_scale4, indices4, updates4, smooth_scales4],
        [var5, var_scale5, indices5, updates5, smooth_scales5]
    ]

def get_init_inputs():
    # Parameters for Slice operation
    start_indices = [0, 0, 0]    # Starting indices for slicing
    end_indices = [16, 16, 16]   # Ending indices for slicing
    strides = [1, 1, 1]          # Stride for slicing
    return [start_indices, end_indices, strides]