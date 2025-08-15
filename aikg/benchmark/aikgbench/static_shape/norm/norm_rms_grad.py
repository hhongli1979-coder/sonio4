import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs RMS Normalization Gradient operation.
    This operation computes gradients for RMS normalization, which is essential for
    training neural networks that use RMS normalization. The gradient computation
    involves backpropagating through the RMS normalization and scaling operations.
    """

    def __init__(self, epsilon=1e-6):
        super(Model, self).__init__()
        self.epsilon = epsilon

    def forward(self, grad_output, x, gamma, rstd):
        """
        Perform RMS Normalization Gradient operation.

        Args:
            grad_output: Gradient of the output of shape (batch_size, seq_len, hidden_size) with float32 dtype
            x: Input tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            gamma: Scale parameter tensor of shape (hidden_size,) with float32 dtype
            rstd: Reciprocal standard deviation from forward pass of shape (batch_size, seq_len, 1) with float32 dtype

        Returns:
            Tuple of (grad_x, grad_gamma) gradients
        """
        # Compute the normalized input from forward pass
        x_normalized = x * rstd

        # Gradient with respect to gamma
        grad_gamma = (grad_output * x_normalized).sum(dim=(0, 1))

        # Gradient with respect to normalized input
        grad_normalized = grad_output * gamma

        # Gradient with respect to input x
        # This involves more complex computation in the full backward pass
        # Simplified version for demonstration
        grad_x = grad_normalized * rstd

        return grad_x, grad_gamma

def get_inputs():
    """
    Generate random input tensors for testing with large model shapes.
    """
    # Large model shapes: batch_size=32, sequence_length=1024, hidden_size=2048
    batch_size, seq_len, hidden_size = 32, 1024, 2048

    # Generate input tensor
    x = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)

    # Generate scale parameter
    gamma = torch.randn(hidden_size, dtype=torch.float32)

    # Generate gradient output
    grad_output = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)

    # Generate rstd from forward pass
    x_squared = x.pow(2)
    x_rms = torch.sqrt(x_squared.mean(dim=-1, keepdim=True) + 1e-6)
    rstd = 1.0 / x_rms

    return [grad_output, x, gamma, rstd]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list of dictionaries
    return [{'epsilon': 1e-6}]  # epsilon=1e-6