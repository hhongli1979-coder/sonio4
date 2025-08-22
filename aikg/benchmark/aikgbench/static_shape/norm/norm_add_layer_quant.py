import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs Add + Layer Normalization + Quantization fused operation.
    This operation adds a residual connection to the input, applies layer normalization,
    and then quantizes the result. This fusion is commonly used in quantized neural networks
    to reduce memory usage while maintaining numerical stability through normalization.
    """

    def __init__(self, epsilon=1e-6):
        super(Model, self).__init__()
        self.epsilon = epsilon

    def forward(self, x, residual, gamma, beta, scale, zero_point):
        """
        Perform Add + Layer Normalization + Quantization fused operation.

        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            residual: Residual tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            gamma: Scale parameter for layer norm of shape (hidden_size,) with float32 dtype
            beta: Shift parameter for layer norm of shape (hidden_size,) with float32 dtype
            scale: Quantization scale factor (float32)
            zero_point: Quantization zero point (float32)

        Returns:
            Quantized output tensor after residual addition and layer normalization
        """
        # Add residual connection
        x_added = x + residual

        # Apply layer normalization
        mean = x_added.mean(dim=-1, keepdim=True)
        var = x_added.var(dim=-1, keepdim=True, unbiased=False)
        x_normalized = (x_added - mean) / torch.sqrt(var + self.epsilon)

        # Apply scale and shift parameters
        output = x_normalized * gamma + beta

        # Quantize to int8
        output_quantized = torch.round(output / scale + zero_point).clamp(-128, 127).to(torch.int8)

        return output_quantized

def get_inputs():
    """
    Generate random input tensors for testing with large model shapes.
    """
    # Batch size: 32 (not divisible by 16)
    # Sequence length: 1024
    # Hidden size: 4096
    batch_size, seq_len, hidden_size = 32, 1024, 4096

    # Generate input and residual tensors
    x = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)
    residual = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)

    # Generate layer norm parameters
    gamma = torch.randn(hidden_size, dtype=torch.float32)
    beta = torch.randn(hidden_size, dtype=torch.float32)

    # Generate quantization parameters
    scale = torch.randn(1, dtype=torch.float32) * 0.1 + 0.01  # Small positive scale
    zero_point = torch.randn(1, dtype=torch.float32) * 10  # Zero point around 0

    return [x, residual, gamma, beta, scale, zero_point]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]