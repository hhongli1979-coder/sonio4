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

def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small tensor size (4, 64, 128) (non-aligned)
    batch_size1, seq_len1, hidden_size1 = 4, 64, 128
    x1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    residual1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    gamma1 = torch.randn(hidden_size1, dtype=torch.float32)
    beta1 = torch.randn(hidden_size1, dtype=torch.float32)
    scale1 = torch.randn(1, dtype=torch.float32) * 0.1 + 0.01  # Small positive scale
    zero_point1 = torch.randn(1, dtype=torch.float32) * 10  # Zero point around 0

    # Case 2: Small tensor size (4, 64, 128) (aligned)
    batch_size2, seq_len2, hidden_size2 = 4, 64, 128
    x2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    residual2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    gamma2 = torch.randn(hidden_size2, dtype=torch.float32)
    beta2 = torch.randn(hidden_size2, dtype=torch.float32)
    scale2 = torch.randn(1, dtype=torch.float32) * 0.1 + 0.01  # Small positive scale
    zero_point2 = torch.randn(1, dtype=torch.float32) * 10  # Zero point around 0

    # Case 3: Medium tensor size (8, 128, 256) (non-aligned)
    batch_size3, seq_len3, hidden_size3 = 8, 128, 256
    x3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    residual3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    gamma3 = torch.randn(hidden_size3, dtype=torch.float32)
    beta3 = torch.randn(hidden_size3, dtype=torch.float32)
    scale3 = torch.randn(1, dtype=torch.float32) * 0.1 + 0.01  # Small positive scale
    zero_point3 = torch.randn(1, dtype=torch.float32) * 10  # Zero point around 0

    # Case 4: Medium tensor size (8, 128, 256) (aligned)
    batch_size4, seq_len4, hidden_size4 = 8, 128, 256
    x4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    residual4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    gamma4 = torch.randn(hidden_size4, dtype=torch.float32)
    beta4 = torch.randn(hidden_size4, dtype=torch.float32)
    scale4 = torch.randn(1, dtype=torch.float32) * 0.1 + 0.01  # Small positive scale
    zero_point4 = torch.randn(1, dtype=torch.float32) * 10  # Zero point around 0

    # Case 5: Large tensor size (16, 256, 512) (non-aligned)
    batch_size5, seq_len5, hidden_size5 = 16, 256, 512
    x5 = torch.randn(batch_size5, seq_len5, hidden_size5, dtype=torch.float32)
    residual5 = torch.randn(batch_size5, seq_len5, hidden_size5, dtype=torch.float32)
    gamma5 = torch.randn(hidden_size5, dtype=torch.float32)
    beta5 = torch.randn(hidden_size5, dtype=torch.float32)
    scale5 = torch.randn(1, dtype=torch.float32) * 0.1 + 0.01  # Small positive scale
    zero_point5 = torch.randn(1, dtype=torch.float32) * 10  # Zero point around 0

    return [
        [x1, residual1, gamma1, beta1, scale1, zero_point1],
        [x2, residual2, gamma2, beta2, scale2, zero_point2],
        [x3, residual3, gamma3, beta3, scale3, zero_point3],
        [x4, residual4, gamma4, beta4, scale4, zero_point4],
        [x5, residual5, gamma5, beta5, scale5, zero_point5]
    ]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]