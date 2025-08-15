import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, inp, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as index and indices as src
        index = var_scale
        src = indices
        
        # torch.scatter(input, dim, index, src, reduce='multiply')
        # Writes all values from the tensor src into input at the indices specified in the index tensor.
        # If reduce is 'multiply', elements in src are multiplied to the original elements in input.
        # Scatter-multiply operations are commonly used in neural networks for:
        # - Implementing specialized attention mechanisms
        # - Applying multiplicative updates
        # - Scaling specific elements in tensors
        return torch.scatter(inp, self.dim, index, src, reduce='multiply')


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape = (1024, 4096)
    inp = torch.randn(shape, dtype=torch.float32)
    
    # Create index tensor for scattering
    index_shape = (shape[0] // 10, shape[1])  # Smaller index tensor
    index = torch.randint(0, shape[0], index_shape, dtype=torch.long)
    
    # Source tensor with the same shape as index
    src = torch.randn(index_shape, dtype=torch.float32)
    
    return [inp, index, src]


def get_init_inputs():
    # Dimension along which to scatter
    # Extract params  # Scatter along the first dimension
    return [1]