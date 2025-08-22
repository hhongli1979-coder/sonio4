import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, normalized_shape=4096):
        super(Model, self).__init__()
        # For this test case, we'll use normalized_shape as the size of the last dimension
        self.normalized_shape = normalized_shape
        self.weight = nn.Parameter(torch.ones(normalized_shape, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(normalized_shape, dtype=torch.float32))

    def forward(self, tensor1, tensor2):
        # AddRmsNorm operation
        # This operation is commonly used in neural networks for:
        # - Combining residual connections with RMS normalization
        # - Used in transformer architectures like T5
        # - Providing an alternative to LayerNorm with potentially better performance
        
        # Perform addition
        added = tensor1 + tensor2
        
        # Apply RMS normalization
        eps = 1e-6
        rms = torch.sqrt(torch.mean(added ** 2, dim=-1, keepdim=True) + eps)
        result = added / rms * self.weight + self.bias
        
        return result

def get_inputs():
    # Batch size: 32 (not divisible by 16)
    # Hidden dimension: 4096
    tensor1 = torch.randn(32, 4096, dtype=torch.float32)
    tensor2 = torch.randn(32, 4096, dtype=torch.float32)
    return [tensor1, tensor2]

def get_init_inputs():
    # Parameters for AddRmsNorm operation
    normalized_shape = 4096
    return [normalized_shape]