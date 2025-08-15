import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as the second operand (y)
        y = var_scale
        
        # Fused operation: gelu_and_mul
        # Computes gelu(x) * y in a single operation
        # This is more efficient than computing gelu and mul separately
        # GeLU (Gaussian Error Linear Unit) is an activation function commonly used in transformer models.
        # The fused operation combines the activation with element-wise multiplication,
        # which is often used in feed-forward networks of transformers.
        gelu_x = torch.nn.functional.gelu(x)
        return torch.mul(gelu_x, y)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    x = torch.randn(1024, 4096, dtype=torch.float32)
    y = torch.randn(1024, 4096, dtype=torch.float32)
    return [x, y]


def get_init_inputs():
    # No parameters needed for gelu_and_mul
    # Extract params
    return []