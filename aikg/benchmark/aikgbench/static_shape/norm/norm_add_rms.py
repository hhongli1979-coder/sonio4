import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, normalized_shape=1024):
        super(Model, self).__init__()
        # For this test case, we'll use normalized_shape as the size of the last dimension
        self.normalized_shape = normalized_shape
        self.weight = nn.Parameter(torch.ones(normalized_shape, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(normalized_shape, dtype=torch.float32))

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # AddRmsNorm operation
        # This operation is commonly used in neural networks for:
        # - Combining residual connections with RMS normalization
        # - Used in transformer architectures like T5
        # - Providing an alternative to LayerNorm with potentially better performance
        
        # Using var_scale as the second tensor to add
        tensor1 = var
        tensor2 = var_scale if var_scale is not None else torch.randn(32, 1024, dtype=torch.float32)
        
        # Perform addition
        added = tensor1 + tensor2
        
        # Apply RMS normalization
        eps = 1e-6
        rms = torch.sqrt(torch.mean(added ** 2, dim=-1, keepdim=True) + eps)
        result = added / rms * self.weight + self.bias
        
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (32, 1024) represents:
    # - 32 batch size (or sequence length)
    # - 1024 hidden dimension
    var = torch.randn(32, 1024, dtype=torch.float32)
    var_scale = torch.randn(32, 1024, dtype=torch.float32)
    return [var, var_scale]

def get_init_inputs():
    # Parameters for AddRmsNorm operation
    normalized_shape = 1024  # Size of the normalized dimension
    return [normalized_shape]