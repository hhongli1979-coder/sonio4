import torch
import torch.nn as nn
import math


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, query, key, value):
        # RoPE Attention - Key component: Q @ K^T with rotary position embeddings
        # This is the core matrix multiplication in attention with rotary embeddings
        batch, num_heads, seq_len, head_dim = query.shape
        
        # Apply rotary position embeddings to query and key
        query_rot = self._apply_rotary_embeddings(query)
        key_rot = self._apply_rotary_embeddings(key)
        
        # Compute Q @ K^T (scaled dot product) with rotary embeddings
        attention_scores = torch.matmul(query_rot, key_rot.transpose(-2, -1))
        
        # Scale the attention scores
        scaling_factor = float(head_dim) ** -0.5
        attention_scores = attention_scores * scaling_factor
        
        # Apply softmax to get attention weights (using fp32 for numerical stability)
        attention_scores_fp32 = attention_scores.to(torch.float32)
        attention_weights_fp32 = torch.nn.functional.softmax(attention_scores_fp32, dim=-1)
        attention_weights = attention_weights_fp32.to(query.dtype)
        
        # Compute the final attention output (weights @ V)
        attention_output = torch.matmul(attention_weights, value)
        
        return attention_output
    
    def _apply_rotary_embeddings(self, x):
        """
        Apply rotary position embeddings to the input tensor.
        """
        batch, num_heads, seq_len, head_dim = x.shape
        
        # Create position indices
        pos = torch.arange(seq_len, dtype=x.dtype, device=x.device).unsqueeze(1)
        
        # Create frequency bands
        dim = head_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(dim, dtype=x.dtype, device=x.device) / dim)
        freqs = pos * freqs.unsqueeze(0)
        
        # Apply rotation
        cos_freqs = torch.cos(freqs).unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, seq_len, dim)
        sin_freqs = torch.sin(freqs).unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, seq_len, dim)
        
        # Reshape x to separate even and odd dimensions
        x_even = x[..., ::2]  # Even dimensions
        x_odd = x[..., 1::2]  # Odd dimensions
        
        # Apply rotation matrix
        x_rot = torch.cat([
            x_even * cos_freqs - x_odd * sin_freqs,
            x_odd * cos_freqs + x_even * sin_freqs
        ], dim=-1)
        
        return x_rot


def get_inputs():
    # Using shapes that are representative of large model computations in transformer models
    # Shape (32, 8, 1024, 64) represents:
    # - 32 batches
    # - 8 attention heads
    # - 1024 sequence length
    # - 64 head dimension
    batch, num_heads, seq_len, head_dim = 32, 8, 1024, 64
    shape = (batch, num_heads, seq_len, head_dim)
    
    query = torch.randn(shape, dtype=torch.bfloat16)
    key = torch.randn(shape, dtype=torch.bfloat16)
    value = torch.randn(shape, dtype=torch.bfloat16)
    return [query, key, value]


def get_init_inputs():
    # No parameters needed for RoPE attention key component
    return []