import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.stack(tensors, dim=0, *, out=None)
        # Concatenates a sequence of tensors along a new dimension.
        # This is a stack operation along dimension 1 (new feature dimension).
        # Stack operations are commonly used in neural networks for:
        # - Combining multiple feature maps into a new dimension
        # - Creating batch dimensions
        # - Implementing certain attention mechanisms
        return torch.stack([var, var_scale], dim=self.dim)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # Two tensors are stacked along a new dimension to get (1024, 2, 4096)
    inp1 = torch.randn(1024, 4096, dtype=torch.float32)
    inp2 = torch.randn(1024, 4096, dtype=torch.float32)
    return [inp1, inp2]


def get_init_inputs():
    # Parameters needed for stack
    dim = 1  # Stack dimension
    return [dim]