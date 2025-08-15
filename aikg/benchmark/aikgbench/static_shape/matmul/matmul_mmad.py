import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Custom matrix multiplication operation (Mmad)
        # Performs matrix multiplication of the matrices var and var_scale.
        # Matrix multiplication is a fundamental operation in neural networks used for:
        # - Linear transformations in fully connected layers
        # - Attention computations in transformers
        # - Convolution operations when expressed as matrix multiplication
        return torch.matmul(var, var_scale)


def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (1024, 512) and (512, 4096) represent typical matrix multiplication dimensions
    # in transformer models (e.g., projecting from embedding dimension to hidden dimension)
    inp1 = torch.randn(1024, 512, dtype=torch.float32)
    inp2 = torch.randn(512, 4096, dtype=torch.float32)
    return [inp1, inp2]


def get_init_inputs():
    # No parameters needed for mmad
    # Extract params
    return []