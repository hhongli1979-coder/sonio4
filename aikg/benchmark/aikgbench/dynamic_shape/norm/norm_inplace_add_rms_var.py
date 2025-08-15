import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs Inplace Add + RMS Normalization fused operation.
    This operation adds a residual connection to the input in-place and then applies RMS normalization.
    RMS normalization is computationally more efficient than full layer normalization as it only
    normalizes by the RMS without subtracting the mean.
    """

    def __init__(self, epsilon=1e-6):
        super(Model, self).__init__()
        self.epsilon = epsilon

    def forward(self, x, residual, gamma):
        """
        Perform Inplace Add + RMS Normalization fused operation.

        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            residual: Residual tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            gamma: Scale parameter tensor of shape (hidden_size,) with float32 dtype

        Returns:
            Output tensor after residual addition and RMS normalization
        """
        # Add residual connection in-place
        x.add_(residual)

        # Compute RMS (Root Mean Square) normalization
        # Unlike LayerNorm, RmsNorm doesn't subtract the mean
        x_squared = x.pow(2)
        x_rms = torch.sqrt(x_squared.mean(dim=-1, keepdim=True) + self.epsilon)
        x_rstd = 1.0 / x_rms

        # Apply normalization
        x_normalized = x * x_rstd

        # Apply scale parameter
        output = x_normalized * gamma

        return output

def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small tensor size (4, 64, 128) (non-aligned)
    batch_size1, seq_len1, hidden_size1 = 4, 64, 128
    x1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    residual1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    gamma1 = torch.randn(hidden_size1, dtype=torch.float32)

    # Case 2: Small tensor size (4, 64, 128) (aligned)
    batch_size2, seq_len2, hidden_size2 = 4, 64, 128
    x2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    residual2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    gamma2 = torch.randn(hidden_size2, dtype=torch.float32)

    # Case 3: Medium tensor size (8, 128, 256) (non-aligned)
    batch_size3, seq_len3, hidden_size3 = 8, 128, 256
    x3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    residual3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    gamma3 = torch.randn(hidden_size3, dtype=torch.float32)

    # Case 4: Medium tensor size (8, 128, 256) (aligned)
    batch_size4, seq_len4, hidden_size4 = 8, 128, 256
    x4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    residual4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    gamma4 = torch.randn(hidden_size4, dtype=torch.float32)

    # Case 5: Large tensor size (16, 256, 512) (non-aligned)
    batch_size5, seq_len5, hidden_size5 = 16, 256, 512
    x5 = torch.randn(batch_size5, seq_len5, hidden_size5, dtype=torch.float32)
    residual5 = torch.randn(batch_size5, seq_len5, hidden_size5, dtype=torch.float32)
    gamma5 = torch.randn(hidden_size5, dtype=torch.float32)

    return [
        [x1, residual1, gamma1],
        [x2, residual2, gamma2],
        [x3, residual3, gamma3],
        [x4, residual4, gamma4],
        [x5, residual5, gamma5]
    ]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]