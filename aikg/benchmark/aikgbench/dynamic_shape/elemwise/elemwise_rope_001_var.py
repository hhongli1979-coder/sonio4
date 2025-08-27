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

    def forward(self, input_tensor):
        # RoPE operation using input_tensor as the main input
        
        def rotate_half(x):
            # Split x into two halves and rotate
            x1 = x[..., :x.shape[-1]//2]
            x2 = x[..., x.shape[-1]//2:]
            return torch.cat((-x2, x1), dim=-1)
        
        # Create frequency bands (simplified)
        seq_len = input_tensor.shape[-2]
        hidden_size = input_tensor.shape[-1]
        position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_size, 2).float() * 
                            (-torch.log(torch.tensor(10000.0)) / hidden_size))
        
        # Calculate sin and cos
        pe = torch.zeros(seq_len, hidden_size, dtype=input_tensor.dtype, device=input_tensor.device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Apply RoPE to input tensor
        # Reshape pe to match input_tensor dimensions for broadcasting
        pe = pe.unsqueeze(0)  # Add batch dimension
        
        # Split input and pe into even and odd components for rotation
        x_even = input_tensor[..., 0::2]
        x_odd = input_tensor[..., 1::2]
        pe_even = pe[..., 0::2]
        pe_odd = pe[..., 1::2]
        
        # Apply rotation
        out_even = x_even * pe_even - x_odd * pe_odd
        out_odd = x_even * pe_odd + x_odd * pe_even
        
        # Interleave the results
        result = torch.empty_like(input_tensor)
        result[..., 0::2] = out_even
        result[..., 1::2] = out_odd
        
        return result

def get_inputs_dyn_list():
    # RoPE variation cases with both aligned and non-aligned shapes
    
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 64, 128) represents a batch of 256 samples with 64 sequence length and 128 hidden size
    var1 = torch.randn(256, 64, 128, dtype=torch.float32)
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 64, 256) represents a batch of 125 samples with 64 sequence length and 256 hidden size
    var2 = torch.randn(125, 64, 256, dtype=torch.float32)
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 64, 384) represents a batch of 512 samples with 64 sequence length and 384 hidden size
    var3 = torch.randn(512, 64, 384, dtype=torch.float32)
    
    # Case 4: Large batch size
    # Shape (1024, 64, 512) represents a batch of 1024 samples with 64 sequence length and 512 hidden size
    var4 = torch.randn(1024, 64, 512, dtype=torch.float32)
    
    return [
        [var1],
        [var2],
        [var3],
        [var4]
    ]

def get_init_inputs():
    # Parameters for RoPE operation
    rotary_coeff = 4
    return [rotary_coeff]