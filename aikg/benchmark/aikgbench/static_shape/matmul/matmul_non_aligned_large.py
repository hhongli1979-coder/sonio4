import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=0.0):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, input, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as mat1, indices as mat2
        mat1 = var_scale
        mat2 = indices
        
        # torch.addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None)
        # Performs the matrix multiplication of the matrices mat1 and mat2,
        # then adds the result to input multiplied by beta.
        return torch.addmm(input, mat1, mat2, beta=self.beta, alpha=self.alpha)


def get_inputs():
    # Using large non-aligned shapes for testing
    # Shape (2047, 4095) represents batched input
    # Shape (2047, 8191) and (8191, 4095) represent large non-standard weight matrices
    input = torch.randn(2047, 4095, dtype=torch.float32)
    mat1 = torch.randn(2047, 8191, dtype=torch.float32)
    mat2 = torch.randn(8191, 4095, dtype=torch.float32)
    return [input, mat1, mat2]


def get_init_inputs():
    # Parameters for addmm
    alpha = 1.0  # Multiplier for the matrix multiplication
    beta = 1.0   # Multiplier for the input tensor
    return [alpha, beta]