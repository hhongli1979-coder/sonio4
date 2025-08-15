import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, layer_shape):
        super(Model, self).__init__()
        self.layer_shape = layer_shape

    def forward(self, inp, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as residual
        residual = var_scale
        
        # Fused operation: skip_layernorm
        # Computes layer_norm(inp + residual, layer_shape, weight, bias) in a single operation
        # This is more efficient than computing add and layer_norm separately
        # Skip layer normalization is commonly used in transformer models with residual connections,
        # where the input and residual are added before applying layer normalization.
        added = inp + residual
        
        # Create weight and bias tensors with the correct shape
        weight = torch.ones(self.layer_shape, dtype=inp.dtype, device=inp.device)
        bias = torch.zeros(self.layer_shape, dtype=inp.dtype, device=inp.device)
        
        return torch.layer_norm(added, self.layer_shape, weight, bias)


def get_inputs():
    # Using a shape that is representative of large model computations in transformer models
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape = (1024, 4096)
    inp = torch.randn(shape, dtype=torch.float32)
    residual = torch.randn(shape, dtype=torch.float32)
    layer_shape = (shape[-1],)  # Normalizing over the last dimension
    weight = torch.randn(layer_shape, dtype=torch.float32)
    bias = torch.randn(layer_shape, dtype=torch.float32)
    return [inp, residual, layer_shape, weight, bias]


def get_init_inputs():
    # Parameters for skip_layernorm
    shape = (1024, 4096)
    layer_shape = (shape[-1],)  # Normalizing over the last dimension
    
    return [layer_shape]