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

    # Generate scale parameter
    gamma = torch.randn(hidden_size, dtype=torch.float32)

    return [x, residual, gamma]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]