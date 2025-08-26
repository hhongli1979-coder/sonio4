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
        
        # Create frequency bands (simplified)
        seq_len = input_tensor.shape[-2]
        hidden_size = input_tensor.shape[-1]
        position = torch.arange(seq_len, dtype=input_tensor.dtype, device=input_tensor.device).unsqueeze(1)
        theta = torch.tensor(float(self.rotary_coeff), dtype=input_tensor.dtype, device=input_tensor.device)
        div_term = torch.exp(torch.arange(0, hidden_size, 2, dtype=input_tensor.dtype, device=input_tensor.device) * 
                            (-torch.log(theta) / hidden_size))
        
        # Calculate sin and cos
        pe = torch.zeros(seq_len, hidden_size, dtype=input_tensor.dtype, device=input_tensor.device)
        pe[:, 0::2] = torch.cos(position * div_term)
        pe[:, 1::2] = torch.sin(position * div_term)
        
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

def get_inputs():
    # Batch size: 32
    # Sequence length: 512
    # Hidden size: 1024
    input_tensor = torch.randn(32, 512, 1024, dtype=torch.float32)
    return [input_tensor]

def get_init_inputs():
    # Parameters for RoPE operation
    rotary_coeff = 4
    return [rotary_coeff]