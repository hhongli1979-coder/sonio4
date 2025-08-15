import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, input, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as mat1, indices as mat2
        mat1 = var_scale
        mat2 = indices
        
        # Simulate INT8 quantized GEMM
        # Convert int8 tensors to float32 for computation
        mat1_float = mat1.to(torch.float32)
        mat2_float = mat2.to(torch.float32)
        
        # torch.addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None)
        # Performs the matrix multiplication of the matrices mat1 and mat2,
        # then adds the result to input multiplied by beta.
        return torch.addmm(input, mat1_float, mat2_float, beta=self.beta, alpha=self.alpha)


def get_inputs():
    # Using shapes that are representative of quantized model computations
    # Shape (1024, 1024) represents batched input
    # Shape (1024, 256) and (256, 1024) represent quantized weight matrices
    # Using int8 dtype for quantized tensors, float32 for others
    input = torch.randn(1024, 1024, dtype=torch.float32)  # Accumulation in FP32
    mat1 = torch.randint(-128, 127, (1024, 256), dtype=torch.int8)
    mat2 = torch.randint(-128, 127, (256, 1024), dtype=torch.int8)
    return [input, mat1, mat2]


def get_init_inputs():
    # Parameters for quantized addmm
    alpha = 1.0  # Multiplier for the matrix multiplication
    beta = 1.0   # Multiplier for the input tensor
    return [alpha, beta]