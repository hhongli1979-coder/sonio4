import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor, residual):
        # Fused operation: skip_layernorm
        # Computes layer_norm(input_tensor + residual, layer_shape, weight, bias) in a single operation
        # This is more efficient than computing add and layer_norm separately
        # Skip layer normalization is commonly used in transformer models with residual connections,
        # where the input and residual are added before applying layer normalization.
        added = input_tensor + residual
        
        # Determine layer_shape from input tensor
        layer_shape = (input_tensor.shape[-1],)  # Normalizing over the last dimension
        
        # Create weight and bias tensors with the correct shape
        weight = torch.ones(layer_shape, dtype=input_tensor.dtype, device=input_tensor.device)
        bias = torch.zeros(layer_shape, dtype=input_tensor.dtype, device=input_tensor.device)
        
        return torch.layer_norm(added, layer_shape, weight, bias)

def get_inputs_dyn_list():
    # Skip layer normalization variation cases with both aligned and non-aligned shapes
    
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    inp1 = torch.randn(256, 4096, dtype=torch.float32)
    residual1 = torch.randn(256, 4096, dtype=torch.float32)
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    inp2 = torch.randn(125, 5120, dtype=torch.float32)
    residual2 = torch.randn(125, 5120, dtype=torch.float32)
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    inp3 = torch.randn(512, 6144, dtype=torch.float32)
    residual3 = torch.randn(512, 6144, dtype=torch.float32)
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    inp4 = torch.randn(1024, 8192, dtype=torch.float32)
    residual4 = torch.randn(1024, 8192, dtype=torch.float32)
    
    return [
        [inp1, residual1],
        [inp2, residual2],
        [inp3, residual3],
        [inp4, residual4]
    ]

def get_init_inputs():
    # Parameters for skip_layernorm
    # For dynamic shape cases, no initialization parameters needed
    return []