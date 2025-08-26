import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, input_tensor, mat1, mat2, bias):
        # torch.addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None)
        # Performs the matrix multiplication of the matrices mat1 and mat2,
        # then adds the result to input multiplied by beta.
        result = torch.addmm(input_tensor, mat1, mat2, beta=self.beta, alpha=self.alpha)
        result = result + bias
        
        return result


def get_inputs():
    input_tensor = torch.randn(1024, 4096, dtype=torch.float32)
    mat1 = torch.randn(1024, 1344, dtype=torch.float32)
    mat2 = torch.randn(1344, 4096, dtype=torch.float32)
    bias = torch.randn(4096, dtype=torch.float32)  # 1D bias term
    return [input_tensor, mat1, mat2, bias]


def get_init_inputs():
    alpha = 1.0
    beta = 1.0
    return [alpha, beta]