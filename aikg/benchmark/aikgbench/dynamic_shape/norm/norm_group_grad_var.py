import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs Group Normalization Gradient operation.
    Group normalization divides channels into groups and normalizes within each group.
    """

    def __init__(self, num_groups=32, epsilon=1e-6):
        super(Model, self).__init__()
        self.num_groups = num_groups
        self.epsilon = epsilon

    def forward(self, grad_output, x, gamma, beta):
        """
        Perform Group Normalization Gradient operation.
        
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
        batch_size, seq_len, hidden_size = x.shape
        groups = self.num_groups
        channels_per_group = hidden_size // groups

        # Reshape for group normalization computation
        x_reshaped = x.view(batch_size, seq_len, groups, channels_per_group)
        
        # Calculate group statistics
        mean = x_reshaped.mean(dim=-1, keepdim=True)
        var = x_reshaped.var(dim=-1, keepdim=True, unbiased=False)
        rstd = torch.rsqrt(var + self.epsilon)

        # Normalized input from forward pass
        x_normalized = (x_reshaped - mean) * rstd

        # Gradients for gamma and beta
        grad_beta = grad_output.sum(dim=(0, 1))
        grad_gamma = (grad_output * x_normalized.view(batch_size, seq_len, hidden_size)).sum(dim=(0, 1))

        # Complete Group Normalization backward pass
        N = channels_per_group  # Number of elements per group
        
        # Gradient w.r.t. normalized input
        grad_x_normalized = (grad_output * gamma).view(batch_size, seq_len, groups, channels_per_group)
        
        # Gradient w.r.t. input x through group normalization
        sum_grad_x_norm = torch.sum(grad_x_normalized, dim=-1, keepdim=True)
        sum_grad_x_norm_centered = torch.sum(grad_x_normalized * (x_reshaped - mean), dim=-1, keepdim=True)
        
        grad_x_reshaped = (1.0 / N) * rstd * (
            N * grad_x_normalized -
            sum_grad_x_norm -
            (x_reshaped - mean) * rstd * rstd * sum_grad_x_norm_centered
        )
        
        grad_x = grad_x_reshaped.view(batch_size, seq_len, hidden_size)
        return grad_x, grad_gamma, grad_beta

def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small tensor size (16, 512, 2048) (smaller than static)
    batch_size1, seq_len1, hidden_size1 = 16, 512, 2048
    x1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    gamma1 = torch.randn(hidden_size1, dtype=torch.float32)
    beta1 = torch.randn(hidden_size1, dtype=torch.float32)
    grad_output1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)

    # Case 2: Medium tensor size (24, 768, 3072) (non-aligned batch, medium hidden)
    batch_size2, seq_len2, hidden_size2 = 24, 768, 3072
    x2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    gamma2 = torch.randn(hidden_size2, dtype=torch.float32)
    beta2 = torch.randn(hidden_size2, dtype=torch.float32)
    grad_output2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)

    # Case 3: Large tensor size (32, 1024, 4096) (aligned, same as static)
    batch_size3, seq_len3, hidden_size3 = 32, 1024, 4096
    x3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    gamma3 = torch.randn(hidden_size3, dtype=torch.float32)
    beta3 = torch.randn(hidden_size3, dtype=torch.float32)
    grad_output3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)

    # Case 4: Very large tensor size (48, 1536, 6144) (non-aligned batch, larger than static)
    batch_size4, seq_len4, hidden_size4 = 48, 1536, 6144
    x4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    gamma4 = torch.randn(hidden_size4, dtype=torch.float32)
    beta4 = torch.randn(hidden_size4, dtype=torch.float32)
    grad_output4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)

    return [
        [grad_output1, x1, gamma1, beta1],
        [grad_output2, x2, gamma2, beta2],
        [grad_output3, x3, gamma3, beta3],
        [grad_output4, x4, gamma4, beta4]
    ]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    num_groups = 32
    epsilon = 1e-6
    return [num_groups, epsilon]
