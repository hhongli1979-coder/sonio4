import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=0.0, trans_a=False, trans_b=False):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.trans_a = trans_a
        self.trans_b = trans_b

    def forward(self, input, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as mat1, indices as mat2
        mat1 = var_scale
        mat2 = indices
        
        # Transpose matrices if needed
        if self.trans_a:
            mat1 = mat1.t()
        if self.trans_b:
            mat2 = mat2.t()
        
        # torch.addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None)
        # Performs the matrix multiplication of the matrices mat1 and mat2,
        # then adds the result to input multiplied by beta.
        return torch.addmm(input, mat1, mat2, beta=self.beta, alpha=self.alpha)


def get_inputs():
    # Using shapes that are representative of large model computations in fully connected layers
    # Shape (1024, 4096) represents batched input
    # Shape (512, 1024) and (4096, 512) represent transposed weight matrices
    input = torch.randn(1024, 4096, dtype=torch.float32)
    mat1 = torch.randn(512, 1024, dtype=torch.float32)  # Will be transposed
    mat2 = torch.randn(4096, 512, dtype=torch.float32)  # Will be transposed
    return [input, mat1, mat2]


def get_init_inputs():
    # Parameters for addmm with transpose
    alpha = 1.0     # Multiplier for the matrix multiplication
    beta = 1.0      # Multiplier for the input tensor
    trans_a = True  # Transpose first matrix
    trans_b = True  # Transpose second matrix
    return [alpha, beta, trans_a, trans_b]