import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, eps=1e-5):
        super(Model, self).__init__()
        self.eps = eps

    def forward(self, x, residual):
        # Fused operation: fused_add_rms_norm
        # Computes RMS normalization with addition in a single operation
        # This is more efficient than computing add and RMS norm separately
        # Fused add RMS normalization is commonly used in transformer models like LLaMA,
        # where the input and residual are added before applying RMS normalization.
        x = x + residual
        variance = x.pow(2).mean(-1, keepdim=True)
        hidden_states = x * torch.rsqrt(variance + self.eps)
        
        # Create weight tensor dynamically based on input shape
        layer_shape = (x.shape[-1],)
        weight = torch.ones(layer_shape, dtype=x.dtype, device=x.device)
        return weight * hidden_states

def get_inputs_dyn_list():
    # Fused add RMS norm variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (16, 512) (non-aligned)
    x1 = torch.randn(16, 512, dtype=torch.float32)
    residual1 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 2: Small tensor size (16, 512) (aligned)
    x2 = torch.randn(16, 512, dtype=torch.float32)
    residual2 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 3: Medium tensor size (32, 1024) (non-aligned)
    x3 = torch.randn(32, 1024, dtype=torch.float32)
    residual3 = torch.randn(32, 1024, dtype=torch.float32)
    
    # Case 4: Medium tensor size (32, 1024) (aligned)
    x4 = torch.randn(32, 1024, dtype=torch.float32)
    residual4 = torch.randn(32, 1024, dtype=torch.float32)
    
    # Case 5: Large tensor size (64, 2048) (non-aligned)
    x5 = torch.randn(64, 2048, dtype=torch.float32)
    residual5 = torch.randn(64, 2048, dtype=torch.float32)
    
    # Case 6: Large tensor size (64, 2048) (aligned)
    x6 = torch.randn(64, 2048, dtype=torch.float32)
    residual6 = torch.randn(64, 2048, dtype=torch.float32)
    
    # Case 7: Very large tensor size (128, 4096) (non-aligned)
    x7 = torch.randn(128, 4096, dtype=torch.float32)
    residual7 = torch.randn(128, 4096, dtype=torch.float32)
    
    # Case 8: Very large tensor size (128, 4096) (aligned)
    x8 = torch.randn(128, 4096, dtype=torch.float32)
    residual8 = torch.randn(128, 4096, dtype=torch.float32)
    
    # Case 9: Extreme tensor size (256, 8192) (non-aligned)
    x9 = torch.randn(256, 8192, dtype=torch.float32)
    residual9 = torch.randn(256, 8192, dtype=torch.float32)
    
    # Case 10: Extreme tensor size (256, 8192) (aligned)
    x10 = torch.randn(256, 8192, dtype=torch.float32)
    residual10 = torch.randn(256, 8192, dtype=torch.float32)
    
    return [
        [x1, residual1],
        [x2, residual2],
        [x3, residual3],
        [x4, residual4],
        [x5, residual5],
        [x6, residual6],
        [x7, residual7],
        [x8, residual8],
        [x9, residual9],
        [x10, residual10]
    ]

def get_init_inputs():
    # Parameters for fused_add_rms_norm
    eps = 1e-5  # Small epsilon value for numerical stability
    return [eps]