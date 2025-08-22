import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs Quantized Add + Layer Normalization fused operation.
    This operation adds two quantized tensors, dequantizes the result, and then applies layer normalization.
    This fusion is commonly used in quantized neural networks to reduce memory usage while
    maintaining numerical stability through normalization.
    """

    def __init__(self, epsilon=1e-6):
        super(Model, self).__init__()
        self.epsilon = epsilon

    def forward(self, x1, x2, scale, offset, gamma, beta):
        """
        Perform Quantized Add + Layer Normalization fused operation.

        Args:
            x1: First quantized input tensor of shape (batch_size, seq_len, hidden_size) with int8 dtype
            x2: Second quantized input tensor of shape (batch_size, seq_len, hidden_size) with int8 dtype
            scale: Scale factor for dequantization (float32)
            offset: Offset factor for dequantization (float32)
            gamma: Scale parameter for layer norm of shape (hidden_size,) with float32 dtype
            beta: Shift parameter for layer norm of shape (hidden_size,) with float32 dtype

        Returns:
            Output tensor after dequantization and layer normalization
        """
        # Dequantize both input tensors
        x1_float = x1.float() * scale + offset
        x2_float = x2.float() * scale + offset

        # Add the dequantized tensors
        x_added = x1_float + x2_float

        # Apply layer normalization
        mean = x_added.mean(dim=-1, keepdim=True)
        var = x_added.var(dim=-1, keepdim=True, unbiased=False)
        x_normalized = (x_added - mean) / torch.sqrt(var + self.epsilon)

        # Apply scale and shift parameters
        output = x_normalized * gamma + beta

        return output

def get_inputs():
    """
    Generate random input tensors for testing with large model shapes.
    """
    # Batch size: 32 (not divisible by 16)
    # Sequence length: 1024
    # Hidden size: 4096
    batch_size, seq_len, hidden_size = 32, 1024, 4096

    # Generate quantized input tensors (int8)
    x1 = torch.randint(-128, 127, (batch_size, seq_len, hidden_size), dtype=torch.int8)
    x2 = torch.randint(-128, 127, (batch_size, seq_len, hidden_size), dtype=torch.int8)

    # Generate dequantization parameters
    scale = torch.randn(1, dtype=torch.float32)
    offset = torch.randn(1, dtype=torch.float32)

    # Generate layer norm parameters
    gamma = torch.randn(hidden_size, dtype=torch.float32)
    beta = torch.randn(hidden_size, dtype=torch.float32)

    return [x1, x2, scale, offset, gamma, beta]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]