import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs Dual Quantized Add + Layer Normalization fused operation.
    This operation adds two quantized tensors with different quantization parameters,
    dequantizes the result, and then applies layer normalization. This fusion is commonly
    used in quantized neural networks where different parts of the network may use
    different quantization schemes.
    """

    def __init__(self, epsilon=1e-6):
        super(Model, self).__init__()
        self.epsilon = epsilon

    def forward(self, x1, x2, scale1, offset1, scale2, offset2, gamma, beta):
        """
        Perform Dual Quantized Add + Layer Normalization fused operation.

        Args:
            x1: First quantized input tensor of shape (batch_size, seq_len, hidden_size) with int8 dtype
            x2: Second quantized input tensor of shape (batch_size, seq_len, hidden_size) with int8 dtype
            scale1: Scale factor for first tensor dequantization (float32)
            offset1: Offset factor for first tensor dequantization (float32)
            scale2: Scale factor for second tensor dequantization (float32)
            offset2: Offset factor for second tensor dequantization (float32)
            gamma: Scale parameter for layer norm of shape (hidden_size,) with float32 dtype
            beta: Shift parameter for layer norm of shape (hidden_size,) with float32 dtype

        Returns:
            Output tensor after dequantization and layer normalization
        """
        # Dequantize both input tensors with their respective parameters
        x1_float = x1.float() * scale1 + offset1
        x2_float = x2.float() * scale2 + offset2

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

    # Generate dequantization parameters for first tensor
    scale1 = torch.randn(1, dtype=torch.float32)
    offset1 = torch.randn(1, dtype=torch.float32)

    # Generate dequantization parameters for second tensor
    scale2 = torch.randn(1, dtype=torch.float32)
    offset2 = torch.randn(1, dtype=torch.float32)

    # Generate layer norm parameters
    gamma = torch.randn(hidden_size, dtype=torch.float32)
    beta = torch.randn(hidden_size, dtype=torch.float32)

    return [x1, x2, scale1, offset1, scale2, offset2, gamma, beta]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]