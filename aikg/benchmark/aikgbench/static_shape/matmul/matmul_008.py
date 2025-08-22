import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=0.0):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta
        # For this test case, we'll create a simple linear layer
        self.linear = nn.Linear(4096, 4096, bias=True)

    def forward(self, A, B, C):
        # GEMM (General Matrix Multiplication) operation
        # This operation is commonly used in neural networks for:
        # - Linear transformations in fully connected layers
        # - Combining input features with learned weights
        # - Implementing y = alpha * A * B + beta * C
        
        # Perform GEMM operation: y = alpha * A * B + beta * C
        result = self.alpha * torch.matmul(A, B) + self.beta * C
        
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (32, 4096) represents:
    # - 32 batch size (or sequence length)
    # - 4096 hidden dimension
    # Batch size: 32 (not divisible by 16)
    # Hidden dimension: 4096 (one of the required hidden dimensions)
    A = torch.randn(32, 4096, dtype=torch.float32)
    B = torch.randn(4096, 4096, dtype=torch.float32)
    C = torch.randn(32, 4096, dtype=torch.float32)
    return [A, B, C]

def get_init_inputs():
    # Parameters for GEMM operation
    alpha = 1.0  # Scaling factor for A * B
    beta = 0.0   # Scaling factor for C
    return [alpha, beta]