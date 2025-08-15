import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, transpose_a=False, transpose_b=False):
        super(Model, self).__init__()
        self.transpose_a = transpose_a
        self.transpose_b = transpose_b

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Transpose matrices if needed
        mat1 = var.t() if self.transpose_a else var
        mat2 = var_scale.t() if self.transpose_b else var_scale
        
        # torch.matmul(input, other, *, out=None)
        # Performs matrix multiplication of the matrices input and other.
        return torch.matmul(mat1, mat2)


def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (512, 1024) and (4096, 512) represent transposed matrix multiplication dimensions
    inp1 = torch.randn(512, 1024, dtype=torch.float32)  # Will be transposed
    inp2 = torch.randn(4096, 512, dtype=torch.float32)  # Will be transposed
    return [inp1, inp2]


def get_init_inputs():
    # Parameters for transpose matmul
    transpose_a = True  # Transpose first matrix
    transpose_b = True  # Transpose second matrix
    return [transpose_a, transpose_b]