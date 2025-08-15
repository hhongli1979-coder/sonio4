import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Rotary Positional Embedding (RoPE) operation.
    This operation is commonly used in neural networks for:
    - Adding positional information to transformer models
    - Used in LLaMA, PaLM, and other large language models
    - Provides rotation-based positional encoding that generalizes well to different sequence lengths
    
    Formula: Applies rotary embedding to query and key tensors using cosine and sine functions
    """
    def __init__(self, rotary_coeff=4):
        super(Model, self).__init__()
        self.rotary_coeff = rotary_coeff

    def forward(self, var):
        # RoPE operation using var as the main input
        
        def rotate_half(x):
            # Split x into two halves and rotate
            x1 = x[..., :x.shape[-1]//2]
            x2 = x[..., x.shape[-1]//2:]
            return torch.cat((-x2, x1), dim=-1)
        
        # Create frequency bands (simplified)
        seq_len = var.shape[-2]
        hidden_size = var.shape[-1]
        position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_size, 2).float() * 
                            (-torch.log(torch.tensor(10000.0)) / hidden_size))
        
        # Calculate sin and cos
        pe = torch.zeros(seq_len, hidden_size, dtype=var.dtype, device=var.device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Apply RoPE to input tensor
        # Reshape pe to match var dimensions for broadcasting
        pe = pe.unsqueeze(0)  # Add batch dimension
        
        # Split input and pe into even and odd components for rotation
        x_even = var[..., 0::2]
        x_odd = var[..., 1::2]
        pe_even = pe[..., 0::2]
        pe_odd = pe[..., 1::2]
        
        # Apply rotation
        out_even = x_even * pe_even - x_odd * pe_odd
        out_odd = x_even * pe_odd + x_odd * pe_even
        
        # Interleave the results
        result = torch.empty_like(var)
        result[..., 0::2] = out_even
        result[..., 1::2] = out_odd
        
        return result

def get_inputs_dyn_list():
    # RoPE variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 64, 128) (non-aligned)
    var1 = torch.randn(4, 64, 128, dtype=torch.float32)
    
    # Case 2: Small tensor size (4, 64, 128) (aligned)
    var2 = torch.randn(4, 64, 128, dtype=torch.float32)
    
    # Case 3: Medium tensor size (8, 128, 256) (non-aligned)
    var3 = torch.randn(8, 128, 256, dtype=torch.float32)
    
    # Case 4: Medium tensor size (8, 128, 256) (aligned)
    var4 = torch.randn(8, 128, 256, dtype=torch.float32)
    
    # Case 5: Large tensor size (16, 256, 512) (non-aligned)
    var5 = torch.randn(16, 256, 512, dtype=torch.float32)
    
    # Case 6: Large tensor size (16, 256, 512) (aligned)
    var6 = torch.randn(16, 256, 512, dtype=torch.float32)
    
    # Case 7: Very large tensor size (32, 512, 1024) (non-aligned)
    var7 = torch.randn(32, 512, 1024, dtype=torch.float32)
    
    # Case 8: Very large tensor size (32, 512, 1024) (aligned)
    var8 = torch.randn(32, 512, 1024, dtype=torch.float32)
    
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
    # Parameters for RoPE operation
    rotary_coeff = 4
    return [rotary_coeff]