import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, layer_shape, weight, eps=1e-5):
        super(Model, self).__init__()
        self.layer_shape = layer_shape
        self.weight = weight
        self.eps = eps

    def forward(self, x, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as residual
        residual = var_scale
        
        # Fused operation: fused_add_rms_norm
        # Computes RMS normalization with addition in a single operation
        # This is more efficient than computing add and RMS norm separately
        # Fused add RMS normalization is commonly used in transformer models like LLaMA,
        # where the input and residual are added before applying RMS normalization.
        x = x + residual
        variance = x.pow(2).mean(-1, keepdim=True)
        hidden_states = x * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states


def get_inputs():
    # Using a shape that is representative of large model computations in transformer models
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape = (1024, 4096)
    x = torch.randn(shape, dtype=torch.float32)
    residual = torch.randn(shape, dtype=torch.float32)
    layer_shape = (shape[-1],)  # Normalizing over the last dimension
    weight = torch.randn(layer_shape, dtype=torch.float32)
    return [x, residual, layer_shape, weight]


def get_init_inputs():
    # Parameters for fused_add_rms_norm
    shape = (1024, 4096)
    layer_shape = (shape[-1],)  # Normalizing over the last dimension
    eps = 1e-5  # Small epsilon value for numerical stability
    
    return [layer_shape, eps]