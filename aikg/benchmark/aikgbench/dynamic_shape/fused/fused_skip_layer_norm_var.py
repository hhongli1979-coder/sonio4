import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, inp, residual):
        # Fused operation: skip_layernorm
        # Computes layer_norm(inp + residual, layer_shape, weight, bias) in a single operation
        # This is more efficient than computing add and layer_norm separately
        # Skip layer normalization is commonly used in transformer models with residual connections,
        # where the input and residual are added before applying layer normalization.
        added = inp + residual
        
        # Determine layer_shape from input tensor
        layer_shape = (inp.shape[-1],)  # Normalizing over the last dimension
        
        # Create weight and bias tensors with the correct shape
        weight = torch.ones(layer_shape, dtype=inp.dtype, device=inp.device)
        bias = torch.zeros(layer_shape, dtype=inp.dtype, device=inp.device)
        
        return torch.layer_norm(added, layer_shape, weight, bias)

def get_inputs_dyn_list():
    # Skip layer normalization variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (16, 512) (non-aligned)
    inp1 = torch.randn(16, 512, dtype=torch.float32)
    residual1 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 2: Small tensor size (16, 512) (aligned)
    inp2 = torch.randn(16, 512, dtype=torch.float32)
    residual2 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 3: Medium tensor size (32, 1024) (non-aligned)
    inp3 = torch.randn(32, 1024, dtype=torch.float32)
    residual3 = torch.randn(32, 1024, dtype=torch.float32)
    
    # Case 4: Medium tensor size (32, 1024) (aligned)
    inp4 = torch.randn(32, 1024, dtype=torch.float32)
    residual4 = torch.randn(32, 1024, dtype=torch.float32)
    
    # Case 5: Large tensor size (64, 2048) (non-aligned)
    inp5 = torch.randn(64, 2048, dtype=torch.float32)
    residual5 = torch.randn(64, 2048, dtype=torch.float32)
    
    # Case 6: Large tensor size (64, 2048) (aligned)
    inp6 = torch.randn(64, 2048, dtype=torch.float32)
    residual6 = torch.randn(64, 2048, dtype=torch.float32)
    
    # Case 7: Very large tensor size (128, 4096) (non-aligned)
    inp7 = torch.randn(128, 4096, dtype=torch.float32)
    residual7 = torch.randn(128, 4096, dtype=torch.float32)
    
    # Case 8: Very large tensor size (128, 4096) (aligned)
    inp8 = torch.randn(128, 4096, dtype=torch.float32)
    residual8 = torch.randn(128, 4096, dtype=torch.float32)
    
    return [
        [inp1, residual1],
        [inp2, residual2],
        [inp3, residual3],
        [inp4, residual4],
        [inp5, residual5],
        [inp6, residual6],
        [inp7, residual7],
        [inp8, residual8]
    ]

def get_init_inputs():
    # Parameters for skip_layernorm
    # For dynamic shape cases, no initialization parameters needed
    return []