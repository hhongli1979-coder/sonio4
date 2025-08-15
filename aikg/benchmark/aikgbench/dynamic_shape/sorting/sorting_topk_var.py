import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, k, dim=-1):
        super(Model, self).__init__()
        self.k = k
        self.dim = dim

    def forward(self, x, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.topk(input, k, dim=-1, largest=True, sorted=True, *, out=None)
        # Returns the k largest elements of the given input tensor along a given dimension.
        # Returns a namedtuple (values, indices) where values is the k largest elements
        # and indices is the indices of the k largest elements in the original tensor.
        # Top-k operations are commonly used in neural networks for:
        # - Implementing attention mechanisms
        # - Selecting the most probable tokens in language models
        # - Non-maximum suppression in object detection
        return torch.topk(x, self.k, dim=self.dim)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    shape1 = (256, 1024)
    x1 = torch.randn(shape1, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape2 = (1024, 4096)
    x2 = torch.randn(shape2, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    shape3 = (2048, 8192)
    x3 = torch.randn(shape3, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    shape4 = (125, 3072)
    x4 = torch.randn(shape4, dtype=torch.float32)
    
    return [
        [x1],  # Case 1 inputs
        [x2],  # Case 2 inputs
        [x3],  # Case 3 inputs
        [x4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Parameters for topk
    k = 5      # Number of top elements to return
    dim = -1   # Dimension along which to find the topk elements (last dimension)
    return [k, dim]