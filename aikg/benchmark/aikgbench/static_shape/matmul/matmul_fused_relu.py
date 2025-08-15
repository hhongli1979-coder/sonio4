import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, has_relu=True):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.has_relu = has_relu

    def forward(self, input, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as mat1, indices as mat2
        mat1 = var_scale
        mat2 = indices
        
        # torch.addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None)
        # Performs the matrix multiplication of the matrices mat1 and mat2,
        # then adds the result to input multiplied by beta.
        result = torch.addmm(input, mat1, mat2, beta=self.beta, alpha=self.alpha)
        
        # Apply ReLU activation if needed
        if self.has_relu:
            result = torch.relu(result)
            
        return result


def get_inputs():
    # Using shapes that are representative of large model computations in fully connected layers
    # Shape (1024, 4096) represents batched input
    # Shape (1024, 512) and (512, 4096) represent weight matrices
    input = torch.randn(1024, 4096, dtype=torch.float32)
    mat1 = torch.randn(1024, 512, dtype=torch.float32)
    mat2 = torch.randn(512, 4096, dtype=torch.float32)
    return [input, mat1, mat2]


def get_init_inputs():
    # Parameters for fused GEMM with ReLU
    alpha = 1.0     # Multiplier for the matrix multiplication
    beta = 1.0      # Multiplier for the input tensor
    has_relu = True # Whether to apply ReLU activation
    return [alpha, beta, has_relu]