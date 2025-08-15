import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.max(input, dim, keepdim=False)
        # Returns a namedtuple (values, indices) where values is the maximum value of each row
        # of the input tensor in the given dimension dim, and indices is the index location of
        # each maximum value found.
        # This operation is commonly used in neural networks for:
        # - Max pooling in convolutional networks
        # - Finding the most activated neuron in a layer
        # - Attention mechanisms in transformers
        return torch.max(var, self.dim)


def get_inputs_dyn_list():
    # Max reduction along dimension 1 variation cases with both aligned and non-aligned shapes (small sizes)
    
    # Case 1: Very small tensor size 7x7 (non-aligned)
    inputs1 = torch.randn(7, 7, dtype=torch.float32)
    
    # Case 2: Very small tensor size 8x8 (aligned)
    inputs2 = torch.randn(8, 8, dtype=torch.float32)
    
    # Case 3: Small tensor size 15x15 (non-aligned)
    inputs3 = torch.randn(15, 15, dtype=torch.float32)
    
    # Case 4: Small tensor size 16x16 (aligned)
    inputs4 = torch.randn(16, 16, dtype=torch.float32)
    
    # Case 5: Small tensor size 31x31 (non-aligned)
    inputs5 = torch.randn(31, 31, dtype=torch.float32)
    
    # Case 6: Small tensor size 32x32 (aligned)
    inputs6 = torch.randn(32, 32, dtype=torch.float32)
    
    # Case 7: Medium tensor size 63x63 (non-aligned)
    inputs7 = torch.randn(63, 63, dtype=torch.float32)
    
    # Case 8: Medium tensor size 64x64 (aligned)
    inputs8 = torch.randn(64, 64, dtype=torch.float32)
    
    # Case 9: Medium tensor size 127x127 (non-aligned)
    inputs9 = torch.randn(127, 127, dtype=torch.float32)
    
    # Case 10: Medium tensor size 128x128 (aligned)
    inputs10 = torch.randn(128, 128, dtype=torch.float32)
    
    return [
        [inputs1],
        [inputs2],
        [inputs3],
        [inputs4],
        [inputs5],
        [inputs6],
        [inputs7],
        [inputs8],
        [inputs9],
        [inputs10]
    ]


def get_init_inputs():
    # Fixed parameters for max reduction along dimension 1
    dim = 1  # Reduce along second dimension (features dimension)
    return [dim]