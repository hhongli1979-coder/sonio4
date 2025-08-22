import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=0.0):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, input_tensor, mat1, mat2):
        # torch.addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None)
        # Performs the matrix multiplication of the matrices mat1 and mat2,
        # then adds the result to input multiplied by beta.
        # This operation is commonly used in neural networks for:
        # - Fully connected layers with bias
        # - Combining linear transformations with bias terms
        return torch.addmm(input_tensor, mat1, mat2, beta=self.beta, alpha=self.alpha)


def get_inputs():
    # Using shapes that are representative of large model computations in fully connected layers
    # Shape (1000, 5120) represents batched input
    # Shape (1000, 2688) and (2688, 5120) represent weight matrices
    # Batch size: 1000 (not divisible by 16)
    # Hidden dimensions: 2688 and 5120 (required hidden dimensions)
    input_tensor = torch.randn(1000, 5120, dtype=torch.float16)
    mat1 = torch.randn(1000, 2688, dtype=torch.float16)
    mat2 = torch.randn(2688, 5120, dtype=torch.float16)
    return [input_tensor, mat1, mat2]


def get_init_inputs():
    # Parameters for addmm
    alpha = 1.0  # Multiplier for the matrix multiplication
    beta = 1.0   # Multiplier for the input tensor
    return [alpha, beta]