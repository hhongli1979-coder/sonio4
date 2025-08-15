import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as index tensor
        index = var_scale
        # torch.gather(input, dim, index, *, sparse_grad=False, out=None)
        # Gathers values along an axis specified by dim.
        # For each element in the output tensor, it takes the value from the input tensor at the position
        # specified by the corresponding element in the index tensor.
        # This operation is commonly used in neural networks for:
        # - Implementing attention mechanisms
        # - Performing embedding lookups
        # - Selecting specific elements based on indices
        return torch.gather(var, dim=self.dim, index=index)


def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # Index shape (1024, 100) represents selecting 100 elements from each sample
    inp = torch.randn(1024, 4096, dtype=torch.float32)
    index = torch.randint(0, 4096, (1024, 100), dtype=torch.long)
    return [inp, index]


def get_init_inputs():
    # Specific dim value for gathering
    # Gather along second dimension (features dimension)
    dim = 1
    return [dim]