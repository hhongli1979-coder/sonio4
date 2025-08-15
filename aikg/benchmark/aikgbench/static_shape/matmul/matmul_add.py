import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as the second matrix and indices as bias
        # torch.matmul(input, other, *, out=None)
        # Performs matrix multiplication of the matrices input and other.
        # This operation is commonly used in neural networks for:
        # - Linear transformations in fully connected layers
        # - Attention computations in transformers
        # - Convolution operations when expressed as matrix multiplication
        return torch.matmul(var, var_scale) + indices


def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (1024, 512) and (512, 4096) represent typical matrix multiplication dimensions
    # in transformer models (e.g., projecting from embedding dimension to hidden dimension)
    inp1 = torch.randn(1024, 512, dtype=torch.float32)
    inp2 = torch.randn(512, 4096, dtype=torch.float32)
    bias = torch.randn(1024, 4096, dtype=torch.float32)
    return [inp1, inp2, bias]


def get_init_inputs():
    # No parameters needed for matmul
    # Extract params
    return []