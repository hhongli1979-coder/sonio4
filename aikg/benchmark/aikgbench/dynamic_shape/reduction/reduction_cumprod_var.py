import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.cumprod(input, dim, *, dtype=None, out=None)
        # Returns the cumulative product of elements of input in the dimension dim.
        # The cumulative product for each element is the product of all previous elements
        # in the specified dimension up to and including the current element.
        # This operation is commonly used in neural networks for:
        # - Computing sequential products in probabilistic models
        # - Implementing certain mathematical transformations
        # - Computing joint probabilities in Bayesian networks
        return torch.cumprod(var, dim=self.dim)


def get_inputs_dyn_list():
    # Cumulative product along dimension 1 variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inputs1 = torch.randn(15, 15, dtype=torch.float32)
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inputs2 = torch.randn(31, 31, dtype=torch.float32)
    
    # Case 3: Small tensor size 32x32 (aligned)
    inputs3 = torch.randn(32, 32, dtype=torch.float32)
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inputs4 = torch.randn(127, 127, dtype=torch.float32)
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inputs5 = torch.randn(128, 128, dtype=torch.float32)
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inputs6 = torch.randn(511, 511, dtype=torch.float32)
    
    # Case 7: Large tensor size 512x512 (aligned)
    inputs7 = torch.randn(512, 512, dtype=torch.float32)
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inputs8 = torch.randn(1023, 1023, dtype=torch.float32)
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inputs9 = torch.randn(1024, 1024, dtype=torch.float32)
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inputs10 = torch.randn(4095, 4095, dtype=torch.float32)
    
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
    # Fixed parameters for cumulative product along dimension 1
    dim = 1  # Compute cumulative product along second dimension (features dimension)
    return [dim]