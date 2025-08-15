import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, inp, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as index
        index = var_scale
        
        # torch.index_select(input, dim, index, *, out=None)
        # Returns a new tensor which indexes the input tensor along dimension dim using the entries in index.
        # Index selection is commonly used in neural networks for:
        # - Gathering specific elements from tensors
        # - Implementing embedding lookups
        # - Selecting specific features or samples
        return torch.index_select(inp, self.dim, index)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape = (1024, 4096)
    inp = torch.randn(shape, dtype=torch.float32)
    
    # Create index tensor selecting about 10% of the elements along dimension 0
    index_size = inp.size(0)
    index = torch.randint(0, index_size, [index_size // 10], dtype=torch.long)
    
    return [inp, index]


def get_init_inputs():
    # Dimension along which to index
    # Extract params  # Index along the first dimension
    return [1]