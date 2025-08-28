import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs RMS Normalization Gradient operation.
    """

    def __init__(self, epsilon=1e-6):
        super(Model, self).__init__()
        self.epsilon = epsilon

    def forward(self, grad_output, x, gamma):
        """
        Perform RMS Normalization Gradient operation.
        
        Args:
            grad_output: Gradient from the next layer, shape (batch_size, seq_len, hidden_size)
            x: Input tensor from forward pass, shape (batch_size, seq_len, hidden_size)
            gamma: Scale parameter, shape (hidden_size,)
            
        Returns:
            grad_x: Gradient w.r.t. input x
            grad_gamma: Gradient w.r.t. gamma parameter
        """
        # Calculate reciprocal standard deviation (rstd) for RMS normalization
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(variance + self.epsilon)
        
        # Normalized input from forward pass
        x_normalized = x * rstd

        # Gradients for gamma and x
        grad_gamma = (grad_output * x_normalized).sum(dim=(0, 1))
        grad_x = (grad_output * gamma) * rstd
        return grad_x, grad_gamma

def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small tensor size (16, 512, 2048) (smaller than static)
    batch_size1, seq_len1, hidden_size1 = 16, 512, 2048
    x1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    gamma1 = torch.randn(hidden_size1, dtype=torch.float32)
    grad_output1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    
    # Case 2: Medium tensor size (24, 768, 2688) (non-aligned batch, medium hidden)
    batch_size2, seq_len2, hidden_size2 = 24, 768, 2688
    x2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    gamma2 = torch.randn(hidden_size2, dtype=torch.float32)
    grad_output2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    
    # Case 3: Large tensor size (32, 1024, 4096) (aligned, same as static)
    batch_size3, seq_len3, hidden_size3 = 32, 1024, 4096
    x3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    gamma3 = torch.randn(hidden_size3, dtype=torch.float32)
    grad_output3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    
    # Case 4: Very large tensor size (48, 1536, 8192) (non-aligned batch, larger than static)
    batch_size4, seq_len4, hidden_size4 = 48, 1536, 8192
    x4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    gamma4 = torch.randn(hidden_size4, dtype=torch.float32)
    grad_output4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    
    return [
        [grad_output1, x1, gamma1],
        [grad_output2, x2, gamma2],
        [grad_output3, x3, gamma3],
        [grad_output4, x4, gamma4]
    ]

def get_init_inputs():
    return [1e-6]  # epsilon
