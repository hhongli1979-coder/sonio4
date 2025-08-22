import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, transpose_a=False, transpose_b=False):
        super(Model, self).__init__()
        self.transpose_a = transpose_a
        self.transpose_b = transpose_b

    def forward(self, matrix1, matrix2):
        # Transpose matrices if needed
        mat1 = matrix1.t() if self.transpose_a else matrix1
        mat2 = matrix2.t() if self.transpose_b else matrix2
        
        # torch.matmul(input, other, *, out=None)
        # Performs matrix multiplication of the matrices input and other.
        return torch.matmul(mat1, mat2)

def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (1344, 1024) and (4096, 1344) represent transposed matrix multiplication dimensions
    matrix1 = torch.randn(1344, 1024, dtype=torch.float32)  # Will be transposed
    matrix2 = torch.randn(4096, 1344, dtype=torch.float32)  # Will be transposed
    return [matrix1, matrix2]

def get_init_inputs():
    # Parameters for transpose matmul
    transpose_a = True  # Transpose first matrix
    transpose_b = True  # Transpose second matrix
    return [transpose_a, transpose_b]