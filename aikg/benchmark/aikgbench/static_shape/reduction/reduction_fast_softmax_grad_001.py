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

def get_inputs():
    # Using shapes that are representative of large model computations
    # var (softmax output) shape: [batch_size, num_heads, seq_len, seq_len] = [32, 16, 512, 512]
    # var_scale (gradient input) shape: [batch_size, num_heads, seq_len, seq_len] = [32, 16, 512, 512]
    var = torch.randn(32, 16, 512, 512, dtype=torch.float16)
    var_scale = torch.randn(32, 16, 512, 512, dtype=torch.float16)
    indices = torch.randint(0, 10, (32, 16, 512, 10), dtype=torch.int64)
    updates = torch.randn(32, 16, 512, 512, dtype=torch.float16)
    smooth_scales = torch.randn(32, 16, 512, 512, dtype=torch.float16)
    return [var, var_scale, indices, updates, smooth_scales]

def get_init_inputs():
    # Parameters for Fast Softmax Gradient operation
    dim = -1  # Dimension along which to apply softmax gradient
    return [dim]