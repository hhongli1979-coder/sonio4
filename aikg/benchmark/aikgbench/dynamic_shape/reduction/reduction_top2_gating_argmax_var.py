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
        # - Gating mechanisms in mixture-of-experts models
        return torch.max(var, dim=self.dim)


def get_inputs_dyn_list():
    # Top-2 gating argmax along dimension 1 variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x4 (non-aligned)
    inputs1 = torch.randn(15, 4, dtype=torch.float32)
    
    # Case 2: Small tensor size 31x4 (non-aligned)
    inputs2 = torch.randn(31, 4, dtype=torch.float32)
    
    # Case 3: Small tensor size 32x4 (aligned)
    inputs3 = torch.randn(32, 4, dtype=torch.float32)
    
    # Case 4: Medium tensor size 127x4 (non-aligned)
    inputs4 = torch.randn(127, 4, dtype=torch.float32)
    
    # Case 5: Medium tensor size 128x4 (aligned)
    inputs5 = torch.randn(128, 4, dtype=torch.float32)
    
    # Case 6: Large tensor size 511x4 (non-aligned)
    inputs6 = torch.randn(511, 4, dtype=torch.float32)
    
    # Case 7: Large tensor size 512x4 (aligned)
    inputs7 = torch.randn(512, 4, dtype=torch.float32)
    
    # Case 8: Very large tensor size 1023x4 (non-aligned)
    inputs8 = torch.randn(1023, 4, dtype=torch.float32)
    
    # Case 9: Very large tensor size 1024x4 (aligned)
    inputs9 = torch.randn(1024, 4, dtype=torch.float32)
    
    # Case 10: Extreme tensor size 4095x4 (non-aligned)
    inputs10 = torch.randn(4095, 4, dtype=torch.float32)
    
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
    # Fixed parameters for top-2 gating argmax along dimension 1
    dim = 1  # Reduce along second dimension (features dimension)
    return [dim]