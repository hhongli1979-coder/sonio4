import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=0.0):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta
        # For this test case, we'll create a simple linear layer
        self.linear = nn.Linear(1024, 1024, bias=True)

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # GEMM (General Matrix Multiplication) operation
        # This operation is commonly used in neural networks for:
        # - Linear transformations in fully connected layers
        # - Combining input features with learned weights
        # - Implementing y = alpha * A * B + beta * C
        
        # Using var_scale as matrix B and indices as matrix C
        A = var
        B = var_scale if var_scale is not None else torch.randn(1024, 1024, dtype=torch.float32)
        C = indices if indices is not None else torch.randn(32, 1024, dtype=torch.float32)
        
        # Perform GEMM operation: y = alpha * A * B + beta * C
        result = self.alpha * torch.matmul(A, B) + self.beta * C
        
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (32, 1024) represents:
    # - 32 batch size (or sequence length)
    # - 1024 hidden dimension
    var = torch.randn(32, 1024, dtype=torch.float32)
    var_scale = torch.randn(1024, 1024, dtype=torch.float32)
    indices = torch.randn(32, 1024, dtype=torch.float32)
    return [var, var_scale, indices]

def get_init_inputs():
    # Parameters for GEMM operation
    params = {
        'alpha': 1.0,  # Scaling factor for A * B
        'beta': 0.0    # Scaling factor for C
    }
    return []