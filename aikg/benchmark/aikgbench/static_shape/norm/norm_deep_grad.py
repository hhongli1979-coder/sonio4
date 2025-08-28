import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs Deep Normalization Gradient operation.
    """

    def __init__(self, epsilon=1e-6, alpha=0.87):
        super(Model, self).__init__()
        self.epsilon = epsilon
        self.alpha = alpha

    def forward(self, grad_output, x, gamma, beta):
        """
        Perform Deep Normalization Gradient operation.
        
        Args:
            grad_output: Gradient from the next layer, shape (batch_size, seq_len, hidden_size)
            x: Input tensor from forward pass, shape (batch_size, seq_len, hidden_size)
            gamma: Scale parameter, shape (hidden_size,)
            beta: Shift parameter, shape (hidden_size,)
            
        Returns:
            grad_x: Gradient w.r.t. input x
            grad_gamma: Gradient w.r.t. gamma parameter
            grad_beta: Gradient w.r.t. beta parameter
        """
        # Calculate forward pass statistics
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        rstd = torch.rsqrt(var + self.epsilon)
        
        # Normalized input from forward pass
        x_normalized = (x - mean) * rstd
        
        # Apply deep normalization scaling
        x_scaled = x_normalized * self.alpha

        # Gradients for gamma and beta
        grad_gamma = (grad_output * x_scaled).sum(dim=(0, 1))
        grad_beta = grad_output.sum(dim=(0, 1))

        # Complete Deep Normalization backward pass
        N = x.shape[-1]  # Number of elements in the normalized dimension
        
        # Gradient w.r.t. scaled input
        grad_x_scaled = grad_output * gamma
        
        # Gradient w.r.t. normalized input (through alpha scaling)
        grad_x_normalized = grad_x_scaled * self.alpha
        
        # Gradient w.r.t. input x through layer normalization
        sum_grad_x_norm = torch.sum(grad_x_normalized, dim=-1, keepdim=True)
        sum_grad_x_norm_centered = torch.sum(grad_x_normalized * (x - mean), dim=-1, keepdim=True)
        
        grad_x = (1.0 / N) * rstd * (
            N * grad_x_normalized -
            sum_grad_x_norm -
            (x - mean) * rstd * rstd * sum_grad_x_norm_centered
        )
        
        return grad_x, grad_gamma, grad_beta


def get_inputs():
    """
    Generate random input tensors for testing with large model shapes.
    """
    batch_size, seq_len, hidden_size = 32, 1024, 4096
    x = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)
    gamma = torch.randn(hidden_size, dtype=torch.float32)
    beta = torch.randn(hidden_size, dtype=torch.float32)
    grad_output = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.float32)
    return [grad_output, x, gamma, beta]


def get_init_inputs():
    epsilon = 1e-6
    alpha = 0.87
    return [epsilon, alpha]