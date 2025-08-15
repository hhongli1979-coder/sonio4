import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs Batch Normalization operation.
    Batch normalization normalizes the input across the batch dimension, which helps
    stabilize training and allows for higher learning rates. This operation computes
    running statistics during training and uses them during inference.
    """

    def __init__(self, epsilon=1e-6, momentum=0.1):
        super(Model, self).__init__()
        self.epsilon = epsilon
        self.momentum = momentum

    def forward(self, x, gamma, beta):
        """
        Perform Batch Normalization operation.

        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            gamma: Scale parameter tensor of shape (hidden_size,) with float32 dtype
            beta: Shift parameter tensor of shape (hidden_size,) with float32 dtype

        Returns:
            Tuple of (output, mean, rstd) where output is the normalized tensor
        """
        # Compute batch statistics during training
        mean = x.mean(dim=(0, 1), keepdim=True)
        var = x.var(dim=(0, 1), keepdim=True, unbiased=False)
        
        # Compute reciprocal standard deviation
        rstd = 1.0 / torch.sqrt(var + self.epsilon)

        # Apply normalization
        x_normalized = (x - mean) * rstd

        # Apply scale and shift parameters
        output = x_normalized * gamma + beta

        return output, mean, rstd

def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small tensor size (4, 64, 128) (non-aligned)
    batch_size1, seq_len1, hidden_size1 = 4, 64, 128
    x1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    gamma1 = torch.randn(hidden_size1, dtype=torch.float32)
    beta1 = torch.randn(hidden_size1, dtype=torch.float32)

    # Case 2: Small tensor size (4, 64, 128) (aligned)
    batch_size2, seq_len2, hidden_size2 = 4, 64, 128
    x2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    gamma2 = torch.randn(hidden_size2, dtype=torch.float32)
    beta2 = torch.randn(hidden_size2, dtype=torch.float32)

    # Case 3: Medium tensor size (8, 128, 256) (non-aligned)
    batch_size3, seq_len3, hidden_size3 = 8, 128, 256
    x3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    gamma3 = torch.randn(hidden_size3, dtype=torch.float32)
    beta3 = torch.randn(hidden_size3, dtype=torch.float32)

    # Case 4: Medium tensor size (8, 128, 256) (aligned)
    batch_size4, seq_len4, hidden_size4 = 8, 128, 256
    x4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    gamma4 = torch.randn(hidden_size4, dtype=torch.float32)
    beta4 = torch.randn(hidden_size4, dtype=torch.float32)

    # Case 5: Large tensor size (16, 256, 512) (non-aligned)
    batch_size5, seq_len5, hidden_size5 = 16, 256, 512
    x5 = torch.randn(batch_size5, seq_len5, hidden_size5, dtype=torch.float32)
    gamma5 = torch.randn(hidden_size5, dtype=torch.float32)
    beta5 = torch.randn(hidden_size5, dtype=torch.float32)

    return [
        [x1, gamma1, beta1],
        [x2, gamma2, beta2],
        [x3, gamma3, beta3],
        [x4, gamma4, beta4],
        [x5, gamma5, beta5]
    ]

def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    # Return parameters as a list
    epsilon = 1e-6
    momentum = 0.1
    return [epsilon, momentum]