import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, loc, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as scale
        scale = var_scale
        
        # torch.normal(mean, std, *, generator=None, out=None)
        # Returns a tensor of random numbers drawn from separate normal distributions
        # whose mean and standard deviation are given.
        # Normal distribution sampling is commonly used in neural networks for:
        # - Weight initialization
        # - Adding noise for regularization
        # - Variational autoencoders
        # - Generative models
        return torch.normal(loc, scale)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape = (1024, 4096)
    loc = torch.full(shape, fill_value=3.0, dtype=torch.float32)   # Mean values
    scale = torch.full(shape, fill_value=10.0, dtype=torch.float32)  # Standard deviation values
    return [loc, scale]


def get_init_inputs():
    # No parameters needed for normal
    # Extract params
    return []