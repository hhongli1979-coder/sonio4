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

def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small tensor size (4, 63, 256) (non-aligned sequence)
    batch_size1, seq_len1, hidden_size1 = 4, 63, 256
    x1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    residual1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    gamma1 = torch.randn(hidden_size1, dtype=torch.float32)
    grad_output1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)

    # Case 2: Medium tensor size (8, 64, 512) (aligned)
    batch_size2, seq_len2, hidden_size2 = 8, 64, 512
    x2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    residual2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    gamma2 = torch.randn(hidden_size2, dtype=torch.float32)
    grad_output2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)

    # Case 3: Large tensor size (16, 127, 1024) (non-aligned sequence)
    batch_size3, seq_len3, hidden_size3 = 16, 127, 1024
    x3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    residual3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    gamma3 = torch.randn(hidden_size3, dtype=torch.float32)
    grad_output3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)

    # Case 4: Very large tensor size (32, 256, 2048) (aligned)
    batch_size4, seq_len4, hidden_size4 = 32, 256, 2048
    x4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    residual4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    gamma4 = torch.randn(hidden_size4, dtype=torch.float32)
    grad_output4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)

    return [
        [grad_output1, x1, residual1, gamma1],
        [grad_output2, x2, residual2, gamma2],
        [grad_output3, x3, residual3, gamma3],
        [grad_output4, x4, residual4, gamma4]
    ]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]