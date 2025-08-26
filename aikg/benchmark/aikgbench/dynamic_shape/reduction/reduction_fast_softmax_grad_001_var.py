import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fast Softmax Gradient operation for backpropagation.
    This operation is commonly used in neural networks for:
    - Computing gradients of softmax operation during backpropagation
    - Optimized version of standard softmax gradient computation
    - Used in efficient transformer implementations
    
    Formula: gradient = softmax_output * (grad_output - sum(softmax_output * grad_output))
    """
    def __init__(self, dim=-1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Fast softmax gradient operation
        # var represents softmax output
        # var_scale represents gradient from next layer
        # indices, updates, and smooth_scales are not used in this operation
        
        # Compute softmax gradient: output * (grad_input - sum(output * grad_input))
        grad_input = var_scale
        output = var
        sum_grad = torch.sum(output * grad_input, dim=self.dim, keepdim=True)
        result = output * (grad_input - sum_grad)
        return result

def get_inputs_dyn_list():
    # Fast Softmax Gradient variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 4, 64, 64) (non-aligned)
    var1 = torch.randn(4, 4, 64, 64, dtype=torch.float16)
    var_scale1 = torch.randn(4, 4, 64, 64, dtype=torch.float16)
    indices1 = torch.randint(0, 10, (4, 4, 64, 10), dtype=torch.int64)
    updates1 = torch.randn(4, 4, 64, 64, dtype=torch.float16)
    smooth_scales1 = torch.randn(4, 4, 64, 64, dtype=torch.float16)
    
    # Case 2: Small tensor size (4, 4, 64, 64) (aligned)
    var2 = torch.randn(4, 4, 64, 64, dtype=torch.float16)
    var_scale2 = torch.randn(4, 4, 64, 64, dtype=torch.float16)
    indices2 = torch.randint(0, 10, (4, 4, 64, 10), dtype=torch.int64)
    updates2 = torch.randn(4, 4, 64, 64, dtype=torch.float16)
    smooth_scales2 = torch.randn(4, 4, 64, 64, dtype=torch.float16)
    
    # Case 3: Medium tensor size (8, 8, 128, 128) (non-aligned)
    var3 = torch.randn(8, 8, 128, 128, dtype=torch.float16)
    var_scale3 = torch.randn(8, 8, 128, 128, dtype=torch.float16)
    indices3 = torch.randint(0, 10, (8, 8, 128, 10), dtype=torch.int64)
    updates3 = torch.randn(8, 8, 128, 128, dtype=torch.float16)
    smooth_scales3 = torch.randn(8, 8, 128, 128, dtype=torch.float16)
    
    # Case 4: Medium tensor size (8, 8, 128, 128) (aligned)
    var4 = torch.randn(8, 8, 128, 128, dtype=torch.float16)
    var_scale4 = torch.randn(8, 8, 128, 128, dtype=torch.float16)
    indices4 = torch.randint(0, 10, (8, 8, 128, 10), dtype=torch.int64)
    updates4 = torch.randn(8, 8, 128, 128, dtype=torch.float16)
    smooth_scales4 = torch.randn(8, 8, 128, 128, dtype=torch.float16)
    
    # Case 5: Large tensor size (16, 16, 256, 256) (non-aligned)
    var5 = torch.randn(16, 16, 256, 256, dtype=torch.float16)
    var_scale5 = torch.randn(16, 16, 256, 256, dtype=torch.float16)
    indices5 = torch.randint(0, 10, (16, 16, 256, 10), dtype=torch.int64)
    updates5 = torch.randn(16, 16, 256, 256, dtype=torch.float16)
    smooth_scales5 = torch.randn(16, 16, 256, 256, dtype=torch.float16)
    
    return [
        [var1, var_scale1, indices1, updates1, smooth_scales1],
        [var2, var_scale2, indices2, updates2, smooth_scales2],
        [var3, var_scale3, indices3, updates3, smooth_scales3],
        [var4, var_scale4, indices4, updates4, smooth_scales4],
        [var5, var_scale5, indices5, updates5, smooth_scales5]
    ]

def get_init_inputs():
    # Parameters for Fast Softmax Gradient operation
    dim = -1  # Dimension along which to apply softmax gradient
    return [dim]