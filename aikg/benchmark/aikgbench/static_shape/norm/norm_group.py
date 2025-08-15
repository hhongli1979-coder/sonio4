import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, num_groups):
        super(Model, self).__init__()
        self.num_groups = num_groups

    def forward(self, inp, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.nn.functional.group_norm(input, num_groups, weight=None, bias=None, eps=1e-05)
        # Applies Group Normalization over a mini-batch of inputs.
        # Group normalization is commonly used in neural networks for:
        # - Normalizing activations in convolutional networks
        # - Providing an alternative to batch normalization
        # - Improving training stability
        
        # Create weight and bias tensors with the correct shape
        # The shape should match the channel dimension (inp.shape[1])
        weight = torch.ones(inp.shape[1], dtype=inp.dtype, device=inp.device)
        bias = torch.zeros(inp.shape[1], dtype=inp.dtype, device=inp.device)
        
        return torch.nn.functional.group_norm(inp, self.num_groups, weight, bias)


def get_inputs():
    # Using a shape that is representative of large model computations in convolutional networks
    # Shape (16, 16, 4096) represents:
    # - 16 batches
    # - 16 channels
    # - 4096 spatial locations (e.g., 64x64 image)
    shape = (16, 16, 4096)
    inp = torch.randn(shape, dtype=torch.float32)
    
    # Group norm parameters
    num_groups = shape[1] // 2  # Number of groups (half the channel dimension)
    weight = torch.randn((shape[1],), dtype=torch.float32)
    bias = torch.randn((shape[1],), dtype=torch.float32)
    
    return [inp, num_groups, weight, bias]


def get_init_inputs():
    # Parameters for group_norm
    shape = (16, 16, 4096)
    num_groups = shape[1] // 2  # Number of groups (half the channel dimension)
    
    return [num_groups]