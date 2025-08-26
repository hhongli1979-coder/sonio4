import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.eps = 1e-6

    def forward(self, var):
        # RMSNorm (Root Mean Square Layer Normalization)
        # This operation is commonly used in neural networks for:
        # - Normalizing activations in transformer models
        # - Providing an alternative to LayerNorm with potentially better performance
        # - Used in models like T5 and some variants of LLaMA
        
        # Calculate root mean square
        rms = torch.sqrt(torch.mean(var ** 2, dim=-1, keepdim=True) + self.eps)
        
        # Create weight dynamically based on the last dimension
        normalized_shape = var.shape[-1]
        weight = torch.ones(normalized_shape, dtype=var.dtype, device=var.device)
        
        # Normalize and apply weight
        result = var / rms * weight
        
        return result

def get_inputs_dyn_list():
    # RMSNorm variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 128) (non-aligned)
    var1 = torch.randn(4, 128, dtype=torch.float32)
    
    # Case 2: Small tensor size (4, 128) (aligned)
    var2 = torch.randn(4, 128, dtype=torch.float32)
    
    # Case 3: Medium tensor size (8, 256) (non-aligned)
    var3 = torch.randn(8, 256, dtype=torch.float32)
    
    # Case 4: Medium tensor size (8, 256) (aligned)
    var4 = torch.randn(8, 256, dtype=torch.float32)
    
    # Case 5: Large tensor size (16, 512) (non-aligned)
    var5 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 6: Large tensor size (16, 512) (aligned)
    var6 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 7: Very large tensor size (32, 1024) (non-aligned)
    var7 = torch.randn(32, 1024, dtype=torch.float32)
    
    # Case 8: Very large tensor size (32, 1024) (aligned)
    var8 = torch.randn(32, 1024, dtype=torch.float32)
    
    return [
        [var1],
        [var2],
        [var3],
        [var4],
        [var5],
        [var6],
        [var7],
        [var8]
    ]

def get_init_inputs():
    # Parameters for RMSNorm
    # For dynamic shape cases, no initialization parameters needed
    return []