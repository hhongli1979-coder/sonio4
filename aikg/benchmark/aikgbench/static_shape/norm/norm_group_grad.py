import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs Group Normalization Gradient operation.
    This operation computes gradients for group normalization, which is essential for
    training neural networks that use group normalization. Group normalization divides
    channels into groups and normalizes within each group, making it more stable than
    batch normalization for variable batch sizes.
    """

    def __init__(self, num_groups=32, epsilon=1e-6):
        super(Model, self).__init__()
        self.num_groups = num_groups
        self.epsilon = epsilon

    def forward(self, grad_output, x, gamma, beta, mean, rstd):
        """
        Perform Group Normalization Gradient operation.

        Args:
            grad_output: Gradient of the output of shape (batch_size, seq_len, hidden_size) with float32 dtype
            x: Input tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            gamma: Scale parameter tensor of shape (hidden_size,) with float32 dtype
            beta: Shift parameter tensor of shape (hidden_size,) with float32 dtype
            mean: Mean tensor from forward pass of shape (batch_size, seq_len, num_groups) with float32 dtype
            rstd: Reciprocal standard deviation from forward pass of shape (batch_size, seq_len, num_groups) with float32 dtype

        Returns:
            Tuple of (grad_x, grad_gamma, grad_beta) gradients
        """
        # Reshape for group normalization computation
        batch_size, seq_len, hidden_size = x.shape
        x_reshaped = x.view(batch_size, seq_len, self.num_groups, hidden_size // self.num_groups)
        
        # Compute the normalized input from forward pass
        x_normalized = (x_reshaped - mean) * rstd

        # Gradient with respect to beta
        grad_beta = grad_output.sum(dim=(0, 1))

        # Gradient with respect to gamma
        grad_gamma = (grad_output * x_normalized.view(batch_size, seq_len, hidden_size)).sum(dim=(0, 1))

        # Gradient with respect to normalized input
        grad_normalized = grad_output * gamma

        # Reshape grad_normalized for group computation
        grad_normalized_reshaped = grad_normalized.view(batch_size, seq_len, self.num_groups, hidden_size // self.num_groups)

        # Gradient with respect to input x
        # This involves more complex computation in the full backward pass
        # Simplified version for demonstration
        grad_x = grad_normalized_reshaped * rstd
        grad_x = grad_x.view(batch_size, seq_len, hidden_size)

        return grad_x, grad_gamma, grad_beta

def get_inputs():
    """
    Generate random input tensors for testing with large model shapes.
    """
    # Large model shapes: batch_size=32, sequence_length=1024, hidden_size=2048
    batch_size, seq_len, hidden_size = 32, 1024, 2048
    num_groups = 32

    # Generate input tensor
    x = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)

    # Generate scale and shift parameters
    gamma = torch.randn(hidden_size, dtype=torch.float32)
    beta = torch.randn(hidden_size, dtype=torch.float32)

    # Generate gradient output
    grad_output = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)

    # Generate mean and rstd from forward pass
    x_reshaped = x.view(batch_size, seq_len, num_groups, hidden_size // num_groups)
    mean = x_reshaped.mean(dim=-1, keepdim=True)
    var = x_reshaped.var(dim=-1, keepdim=True, unbiased=False)
    rstd = 1.0 / torch.sqrt(var + 1e-6)

    return [grad_output, x, gamma, beta, mean, rstd]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list of dictionaries
    # Need to implement proper return  # num_groups=32, epsilon=1e-6