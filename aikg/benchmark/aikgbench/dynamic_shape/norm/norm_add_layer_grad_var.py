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

    def forward(self, grad_output, x, residual, gamma, beta, mean, rstd):
        """
        Perform Add + Layer Normalization Gradient operation.

        Args:
            grad_output: Gradient of the output of shape (batch_size, seq_len, hidden_size) with float32 dtype
            x: Input tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            residual: Residual tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            gamma: Scale parameter tensor of shape (hidden_size,) with float32 dtype
            beta: Shift parameter tensor of shape (hidden_size,) with float32 dtype
            mean: Mean tensor from forward pass of shape (batch_size, seq_len, 1) with float32 dtype
            rstd: Reciprocal standard deviation from forward pass of shape (batch_size, seq_len, 1) with float32 dtype

        Returns:
            Tuple of (grad_x, grad_residual, grad_gamma, grad_beta) gradients
        """
        # Compute the normalized input from forward pass
        x_added = x + residual
        x_normalized = (x_added - mean) * rstd

        # Gradient with respect to beta
        grad_beta = grad_output.sum(dim=(0, 1))

        # Gradient with respect to gamma
        grad_gamma = (grad_output * x_normalized).sum(dim=(0, 1))

        # Gradient with respect to normalized input
        grad_normalized = grad_output * gamma

        # Gradient with respect to x_added
        grad_x_added = grad_normalized

        # Gradient with respect to x and residual (both get the same gradient)
        grad_x = grad_x_added
        grad_residual = grad_x_added

        return grad_x, grad_residual, grad_gamma, grad_beta

def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small tensor size (4, 64, 128) (non-aligned)
    batch_size1, seq_len1, hidden_size1 = 4, 64, 128
    x1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    residual1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    gamma1 = torch.randn(hidden_size1, dtype=torch.float32)
    beta1 = torch.randn(hidden_size1, dtype=torch.float32)
    grad_output1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    x_added1 = x1 + residual1
    mean1 = x_added1.mean(dim=-1, keepdim=True)
    var1 = x_added1.var(dim=-1, keepdim=True, unbiased=False)
    rstd1 = 1.0 / torch.sqrt(var1 + 1e-6)

    # Case 2: Small tensor size (4, 64, 128) (aligned)
    batch_size2, seq_len2, hidden_size2 = 4, 64, 128
    x2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    residual2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    gamma2 = torch.randn(hidden_size2, dtype=torch.float32)
    beta2 = torch.randn(hidden_size2, dtype=torch.float32)
    grad_output2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    x_added2 = x2 + residual2
    mean2 = x_added2.mean(dim=-1, keepdim=True)
    var2 = x_added2.var(dim=-1, keepdim=True, unbiased=False)
    rstd2 = 1.0 / torch.sqrt(var2 + 1e-6)

    # Case 3: Medium tensor size (8, 128, 256) (non-aligned)
    batch_size3, seq_len3, hidden_size3 = 8, 128, 256
    x3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    residual3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    gamma3 = torch.randn(hidden_size3, dtype=torch.float32)
    beta3 = torch.randn(hidden_size3, dtype=torch.float32)
    grad_output3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    x_added3 = x3 + residual3
    mean3 = x_added3.mean(dim=-1, keepdim=True)
    var3 = x_added3.var(dim=-1, keepdim=True, unbiased=False)
    rstd3 = 1.0 / torch.sqrt(var3 + 1e-6)

    # Case 4: Medium tensor size (8, 128, 256) (aligned)
    batch_size4, seq_len4, hidden_size4 = 8, 128, 256
    x4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    residual4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    gamma4 = torch.randn(hidden_size4, dtype=torch.float32)
    beta4 = torch.randn(hidden_size4, dtype=torch.float32)
    grad_output4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    x_added4 = x4 + residual4
    mean4 = x_added4.mean(dim=-1, keepdim=True)
    var4 = x_added4.var(dim=-1, keepdim=True, unbiased=False)
    rstd4 = 1.0 / torch.sqrt(var4 + 1e-6)

    # Case 5: Large tensor size (16, 256, 512) (non-aligned)
    batch_size5, seq_len5, hidden_size5 = 16, 256, 512
    x5 = torch.randn(batch_size5, seq_len5, hidden_size5, dtype=torch.float32)
    residual5 = torch.randn(batch_size5, seq_len5, hidden_size5, dtype=torch.float32)
    gamma5 = torch.randn(hidden_size5, dtype=torch.float32)
    beta5 = torch.randn(hidden_size5, dtype=torch.float32)
    grad_output5 = torch.randn(batch_size5, seq_len5, hidden_size5, dtype=torch.float32)
    x_added5 = x5 + residual5
    mean5 = x_added5.mean(dim=-1, keepdim=True)
    var5 = x_added5.var(dim=-1, keepdim=True, unbiased=False)
    rstd5 = 1.0 / torch.sqrt(var5 + 1e-6)

    return [
        [grad_output1, x1, residual1, gamma1, beta1, mean1, rstd1],
        [grad_output2, x2, residual2, gamma2, beta2, mean2, rstd2],
        [grad_output3, x3, residual3, gamma3, beta3, mean3, rstd3],
        [grad_output4, x4, residual4, gamma4, beta4, mean4, rstd4],
        [grad_output5, x5, residual5, gamma5, beta5, mean5, rstd5]
    ]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    return [epsilon]