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
    
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    x1 = torch.randn(256, 4096, dtype=torch.float32)
    residual1 = torch.randn(256, 4096, dtype=torch.float32)
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    x2 = torch.randn(125, 5120, dtype=torch.float32)
    residual2 = torch.randn(125, 5120, dtype=torch.float32)
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    x3 = torch.randn(512, 6144, dtype=torch.float32)
    residual3 = torch.randn(512, 6144, dtype=torch.float32)
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    x4 = torch.randn(1024, 8192, dtype=torch.float32)
    residual4 = torch.randn(1024, 8192, dtype=torch.float32)
    
    return [
        [x1, residual1],
        [x2, residual2],
        [x3, residual3],
        [x4, residual4]
    ]

def get_init_inputs():
    # Parameters for fused_add_rms_norm
    eps = 1e-5  # Small epsilon value for numerical stability
    return [eps]