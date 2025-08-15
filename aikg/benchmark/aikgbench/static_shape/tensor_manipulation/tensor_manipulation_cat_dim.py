import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=0):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale and indices as additional tensors to concatenate
        # torch.cat(tensors, dim=0, *, out=None)
        # Concatenates the given sequence of tensors in the given dimension.
        # This operation is commonly used in neural networks for:
        # - Combining feature maps from different sources
        # - Implementing skip connections in ResNet-like architectures
        # - Merging batch dimensions or sequence dimensions
        return torch.cat([var, var_scale, indices], dim=self.dim)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (512, 4096) represents one third of the batch dimension
    # Three tensors are concatenated along the batch dimension to get (1024, 4096)
    inp1 = torch.randn(512, 4096, dtype=torch.float32)
    inp2 = torch.randn(512, 4096, dtype=torch.float32)
    inp3 = torch.randn(512, 4096, dtype=torch.float32)
    return [inp1, inp2, inp3]


def get_init_inputs():
    # Specific dim value for concatenation
    dim = 0  # Concatenate along the batch dimension
    return [dim]