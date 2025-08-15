import torch
import torch.nn as nn

class Model(nn.Module):
    """
    RMS Normalization operation that normalizes the input tensor using RMS normalization.
    This operation is commonly used in neural networks for:
    - Normalizing activations in transformer models
    - Used in LLaMA and other large language models
    - Provides an alternative to Layer Normalization with better performance
    
    Formula: output = (x / sqrt(mean(x^2) + epsilon)) * gamma
    """
    def __init__(self, epsilon=1e-5, rstd=True):
        super(Model, self).__init__()
        self.epsilon = epsilon
        self.rstd = rstd

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # RMS normalization with gamma parameter (var_scale)
        # indices, updates, and smooth_scales are not used in this operation
        
        # Calculate RMS normalization
        variance = var.pow(2).mean(dim=-1, keepdim=True)
        if self.rstd:
            rstd = torch.rsqrt(variance + self.epsilon)
            result = var * rstd
        else:
            std = torch.sqrt(variance + self.epsilon)
            result = var / std
            
        # Apply scale parameter (gamma)
        result = result * var_scale
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # var shape: [batch_size, sequence_length, hidden_size] = [32, 1024, 4096]
    # var_scale (gamma) shape: [hidden_size] = [4096]
    var = torch.randn(32, 1024, 4096, dtype=torch.float32)
    var_scale = torch.randn(4096, dtype=torch.float32)
    indices = torch.randint(0, 10, (32, 1024, 10), dtype=torch.int64)
    updates = torch.randn(32, 1024, 4096, dtype=torch.float32)
    smooth_scales = torch.randn(32, 1024, 4096, dtype=torch.float32)
    return [var, var_scale, indices, updates, smooth_scales]

def get_init_inputs():
    # Parameters for RMS Normalization operation
    return [1e-5, True]