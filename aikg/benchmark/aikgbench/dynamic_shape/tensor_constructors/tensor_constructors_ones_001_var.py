import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Ones operation that creates a tensor filled with ones.
    This operation is commonly used in neural networks for:
    - Creating identity matrices
    - Initializing weight tensors
    - Used in various mathematical operations
    
    Formula: Create a tensor filled with 1.0 values
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Ones operation using var as the shape reference
        # var_scale, indices, updates, and smooth_scales are not used in this operation
        
        # Create a tensor filled with ones and same shape as var
        result = torch.ones_like(var)
        return result


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # var (shape reference) shape: [batch_size, sequence_length, hidden_size] = [16, 256, 512]
    var1 = torch.randn(16, 256, 512, dtype=torch.float32)
    var_scale1 = torch.randn(16, 256, 512, dtype=torch.float32)
    indices1 = torch.randint(0, 10, (16, 256, 10), dtype=torch.int64)
    updates1 = torch.randn(16, 256, 512, dtype=torch.float32)
    smooth_scales1 = torch.randn(16, 256, 512, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # var (shape reference) shape: [batch_size, sequence_length, hidden_size] = [32, 512, 1024]
    var2 = torch.randn(32, 512, 1024, dtype=torch.float32)
    var_scale2 = torch.randn(32, 512, 1024, dtype=torch.float32)
    indices2 = torch.randint(0, 10, (32, 512, 10), dtype=torch.int64)
    updates2 = torch.randn(32, 512, 1024, dtype=torch.float32)
    smooth_scales2 = torch.randn(32, 512, 1024, dtype=torch.float32)
    
    # Case 3: Large shapes
    # var (shape reference) shape: [batch_size, sequence_length, hidden_size] = [64, 1024, 2048]
    var3 = torch.randn(64, 1024, 2048, dtype=torch.float32)
    var_scale3 = torch.randn(64, 1024, 2048, dtype=torch.float32)
    indices3 = torch.randint(0, 10, (64, 1024, 10), dtype=torch.int64)
    updates3 = torch.randn(64, 1024, 2048, dtype=torch.float32)
    smooth_scales3 = torch.randn(64, 1024, 2048, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # var (shape reference) shape: [batch_size, sequence_length, hidden_size] = [25, 384, 768]
    var4 = torch.randn(25, 384, 768, dtype=torch.float32)
    var_scale4 = torch.randn(25, 384, 768, dtype=torch.float32)
    indices4 = torch.randint(0, 10, (25, 384, 10), dtype=torch.int64)
    updates4 = torch.randn(25, 384, 768, dtype=torch.float32)
    smooth_scales4 = torch.randn(25, 384, 768, dtype=torch.float32)
    
    return [
        [var1, var_scale1, indices1, updates1, smooth_scales1],  # Case 1 inputs
        [var2, var_scale2, indices2, updates2, smooth_scales2],  # Case 2 inputs
        [var3, var_scale3, indices3, updates3, smooth_scales3],  # Case 3 inputs
        [var4, var_scale4, indices4, updates4, smooth_scales4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters for Ones operation
    return []