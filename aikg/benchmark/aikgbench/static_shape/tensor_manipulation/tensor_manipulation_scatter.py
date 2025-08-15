import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=-1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.scatter(input, dim, index, src, *, reduce=None, out=None)
        # Writes all values from the tensor src into input at the indices specified in the index tensor.
        # This operation is commonly used in neural networks for:
        # - Updating specific positions in tensors
        # - Implementing sparse operations
        # - Applying positional encodings
        return torch.scatter(var, self.dim, var_scale, indices)


def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # Index shape (1024, 100) represents updating 100 elements in each sample
    # Source shape (1024, 100) represents the values to scatter
    inp = torch.randn(1024, 4096, dtype=torch.float32)
    index = torch.randint(0, 4096, (1024, 100), dtype=torch.long)
    src = torch.randn(1024, 100, dtype=torch.float32)
    return [inp, index, src]


def get_init_inputs():
    # Parameters needed for scatter
    dim = -1  # Scatter dimension
    return [dim]