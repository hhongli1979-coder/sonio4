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

def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small tensor size (4, 64, 128) (non-aligned)
    batch_size1, seq_len1, hidden_size1 = 4, 64, 128
    x1_1 = torch.randint(-128, 127, (batch_size1, seq_len1, hidden_size1), dtype=torch.int8)
    x2_1 = torch.randint(-128, 127, (batch_size1, seq_len1, hidden_size1), dtype=torch.int8)
    scale1_1 = torch.randn(1, dtype=torch.float32)
    offset1_1 = torch.randn(1, dtype=torch.float32)
    scale2_1 = torch.randn(1, dtype=torch.float32)
    offset2_1 = torch.randn(1, dtype=torch.float32)
    gamma1 = torch.randn(hidden_size1, dtype=torch.float32)
    beta1 = torch.randn(hidden_size1, dtype=torch.float32)

    # Case 2: Small tensor size (4, 64, 128) (aligned)
    batch_size2, seq_len2, hidden_size2 = 4, 64, 128
    x1_2 = torch.randint(-128, 127, (batch_size2, seq_len2, hidden_size2), dtype=torch.int8)
    x2_2 = torch.randint(-128, 127, (batch_size2, seq_len2, hidden_size2), dtype=torch.int8)
    scale1_2 = torch.randn(1, dtype=torch.float32)
    offset1_2 = torch.randn(1, dtype=torch.float32)
    scale2_2 = torch.randn(1, dtype=torch.float32)
    offset2_2 = torch.randn(1, dtype=torch.float32)
    gamma2 = torch.randn(hidden_size2, dtype=torch.float32)
    beta2 = torch.randn(hidden_size2, dtype=torch.float32)

    # Case 3: Medium tensor size (8, 128, 256) (non-aligned)
    batch_size3, seq_len3, hidden_size3 = 8, 128, 256
    x1_3 = torch.randint(-128, 127, (batch_size3, seq_len3, hidden_size3), dtype=torch.int8)
    x2_3 = torch.randint(-128, 127, (batch_size3, seq_len3, hidden_size3), dtype=torch.int8)
    scale1_3 = torch.randn(1, dtype=torch.float32)
    offset1_3 = torch.randn(1, dtype=torch.float32)
    scale2_3 = torch.randn(1, dtype=torch.float32)
    offset2_3 = torch.randn(1, dtype=torch.float32)
    gamma3 = torch.randn(hidden_size3, dtype=torch.float32)
    beta3 = torch.randn(hidden_size3, dtype=torch.float32)

    # Case 4: Medium tensor size (8, 128, 256) (aligned)
    batch_size4, seq_len4, hidden_size4 = 8, 128, 256
    x1_4 = torch.randint(-128, 127, (batch_size4, seq_len4, hidden_size4), dtype=torch.int8)
    x2_4 = torch.randint(-128, 127, (batch_size4, seq_len4, hidden_size4), dtype=torch.int8)
    scale1_4 = torch.randn(1, dtype=torch.float32)
    offset1_4 = torch.randn(1, dtype=torch.float32)
    scale2_4 = torch.randn(1, dtype=torch.float32)
    offset2_4 = torch.randn(1, dtype=torch.float32)
    gamma4 = torch.randn(hidden_size4, dtype=torch.float32)
    beta4 = torch.randn(hidden_size4, dtype=torch.float32)

    # Case 5: Large tensor size (16, 256, 512) (non-aligned)
    batch_size5, seq_len5, hidden_size5 = 16, 256, 512
    x1_5 = torch.randint(-128, 127, (batch_size5, seq_len5, hidden_size5), dtype=torch.int8)
    x2_5 = torch.randint(-128, 127, (batch_size5, seq_len5, hidden_size5), dtype=torch.int8)
    scale1_5 = torch.randn(1, dtype=torch.float32)
    offset1_5 = torch.randn(1, dtype=torch.float32)
    scale2_5 = torch.randn(1, dtype=torch.float32)
    offset2_5 = torch.randn(1, dtype=torch.float32)
    gamma5 = torch.randn(hidden_size5, dtype=torch.float32)
    beta5 = torch.randn(hidden_size5, dtype=torch.float32)

    return [
        [x1_1, x2_1, scale1_1, offset1_1, scale2_1, offset2_1, gamma1, beta1],
        [x1_2, x2_2, scale1_2, offset1_2, scale2_2, offset2_2, gamma2, beta2],
        [x1_3, x2_3, scale1_3, offset1_3, scale2_3, offset2_3, gamma3, beta3],
        [x1_4, x2_4, scale1_4, offset1_4, scale2_4, offset2_4, gamma4, beta4],
        [x1_5, x2_5, scale1_5, offset1_5, scale2_5, offset2_5, gamma5, beta5]
    ]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]