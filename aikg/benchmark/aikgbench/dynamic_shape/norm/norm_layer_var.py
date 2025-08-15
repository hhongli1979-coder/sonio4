import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, inp):
        # torch.layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-05, cudnn_enable=True)
        # Applies Layer Normalization over a mini-batch of inputs.
        # Layer normalization is commonly used in neural networks for:
        # - Stabilizing training dynamics
        # - Reducing internal covariate shift
        # - Normalizing activations across feature dimensions
        
        # For dynamic shape cases, we determine the normalized_shape from the input tensor
        normalized_shape = (inp.shape[-1],)  # Normalizing over the last dimension
        
        # Create weight and bias tensors with the correct shape
        weight = torch.ones(normalized_shape, dtype=inp.dtype, device=inp.device)
        bias = torch.zeros(normalized_shape, dtype=inp.dtype, device=inp.device)
        
        return torch.layer_norm(inp, normalized_shape, weight, bias)


def get_inputs_dyn_list():
    # Layer normalization variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (1, 15, 15) (non-aligned)
    inp1 = torch.randn(1, 15, 15, dtype=torch.float32)
    
    # Case 2: Small tensor size (1, 31, 31) (non-aligned)
    inp2 = torch.randn(1, 31, 31, dtype=torch.float32)
    
    # Case 3: Small tensor size (1, 32, 32) (aligned)
    inp3 = torch.randn(1, 32, 32, dtype=torch.float32)
    
    # Case 4: Medium tensor size (4, 63, 63) (non-aligned)
    inp4 = torch.randn(4, 63, 63, dtype=torch.float32)
    
    # Case 5: Medium tensor size (4, 64, 64) (aligned)
    inp5 = torch.randn(4, 64, 64, dtype=torch.float32)
    
    # Case 6: Large tensor size (8, 127, 127) (non-aligned)
    inp6 = torch.randn(8, 127, 127, dtype=torch.float32)
    
    # Case 7: Large tensor size (8, 128, 128) (aligned)
    inp7 = torch.randn(8, 128, 128, dtype=torch.float32)
    
    # Case 8: Very large tensor size (16, 255, 255) (non-aligned)
    inp8 = torch.randn(16, 255, 255, dtype=torch.float32)
    
    # Case 9: Very large tensor size (16, 256, 256) (aligned)
    inp9 = torch.randn(16, 256, 256, dtype=torch.float32)
    
    # Case 10: Extreme tensor size (32, 511, 511) (non-aligned)
    inp10 = torch.randn(32, 511, 511, dtype=torch.float32)
    
    return [
        [inp1],
        [inp2],
        [inp3],
        [inp4],
        [inp5],
        [inp6],
        [inp7],
        [inp8],
        [inp9],
        [inp10]
    ]


def get_init_inputs():
    # Layer normalization parameters
    # For dynamic shape cases, we don't need to pass weight and bias as initialization parameters
    # They will be created in the forward method based on the input tensor
    normalized_shape = None  # This will be determined dynamically
    return []