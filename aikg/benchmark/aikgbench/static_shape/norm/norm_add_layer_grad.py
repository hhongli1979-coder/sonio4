import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs Add + Layer Normalization Gradient operation.
    This operation computes gradients for the add + layer normalization fusion operation.
    It's commonly used in training neural networks where the forward pass includes
    residual connections followed by layer normalization.
    """

    def __init__(self, epsilon=1e-6):
        super(Model, self).__init__()
        self.epsilon = epsilon

    def forward(self, grad_output, x, residual, gamma):
        """
        Perform Add + Layer Normalization Gradient operation.
        
        This function computes the backward pass for the fused operation:
        1. x_added = x + residual
        2. normalized = normalize(x_added) 
        3. output = gamma * normalized

        Args:
            grad_output: Gradient of the output of shape (batch_size, seq_len, hidden_size) with float32 dtype
            x: Input tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            residual: Residual tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            gamma: Scale parameter tensor of shape (hidden_size,) with float32 dtype

        Returns:
            Tuple of (grad_x, grad_residual, grad_gamma) gradients
        """
        # Step 1: Add operation
        x_added = x + residual
        
        # Step 2: Layer normalization forward pass (without beta)
        mean = torch.mean(x_added, dim=-1, keepdim=True)
        var = torch.var(x_added, dim=-1, keepdim=True, unbiased=False)
        rstd = torch.rsqrt(var + self.epsilon)
        
        # Normalized input
        x_normalized = (x_added - mean) * rstd
        
        # Forward pass: output = gamma * x_normalized (no bias term)
        # output = gamma.unsqueeze(0).unsqueeze(0) * x_normalized
        
        # Step 3: Backward pass gradients
        
        # Gradient with respect to gamma: ∂L/∂γ = ∂L/∂output * ∂output/∂γ = grad_output * x_normalized
        grad_gamma = torch.sum(grad_output * x_normalized, dim=(0, 1))

        # Gradient with respect to normalized input: ∂L/∂x_norm = ∂L/∂output * ∂output/∂x_norm = grad_output * gamma
        grad_x_normalized = grad_output * gamma.unsqueeze(0).unsqueeze(0)
        
        # Step 4: Gradient with respect to x_added through layer normalization
        # This is the complex part: ∂L/∂x_added = ∂L/∂x_norm * ∂x_norm/∂x_added
        
        N = x_added.shape[-1]  # Number of elements in the normalized dimension (hidden_size)
        
        # Precompute sums for efficiency - sum over the feature dimension (dim=-1)
        sum_grad_x_norm = torch.sum(grad_x_normalized, dim=-1, keepdim=True)  # Shape: (batch_size, seq_len, 1)
        sum_grad_x_norm_centered = torch.sum(grad_x_normalized * (x_added - mean), dim=-1, keepdim=True)  # Shape: (batch_size, seq_len, 1)
        
        # Complete layer norm backward formula
        grad_x_added = (1.0 / N) * rstd * (
            N * grad_x_normalized - 
            sum_grad_x_norm - 
            (x_added - mean) * rstd * rstd * sum_grad_x_norm_centered
        )

        # Step 5: Gradient with respect to x and residual
        # Since x_added = x + residual, gradients w.r.t. x and residual are identical
        grad_x = grad_x_added
        grad_residual = grad_x_added
        
        return grad_x, grad_residual, grad_gamma


def get_inputs():
    """
    Generate random input tensors for testing with large model shapes.
    """
    # Batch size: 32
    # Sequence length: 1024
    # Hidden size: 4096
    batch_size, seq_len, hidden_size = 32, 1024, 4096

    # Generate input and residual tensors
    x = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)
    residual = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)

    # Generate scale parameter (no bias parameter needed)
    gamma = torch.randn(hidden_size, dtype=torch.float32)

    # Generate gradient output
    grad_output = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)

    return [grad_output, x, residual, gamma]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]