import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Layer Normalization operation that normalizes the input tensor along the last dimension.
    This operation is commonly used in neural networks for:
    - Normalizing activations in transformer models
    - Used in most transformer-based architectures like BERT, GPT, etc.
    - Stabilizes training and allows higher learning rates
    
    Formula: output = (x - mean) / sqrt(variance + epsilon) * gamma + beta
    """
    def __init__(self, normalized_shape=10, epsilon=1e-5):
        super(Model, self).__init__()
        self.normalized_shape = normalized_shape
        self.epsilon = epsilon

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Layer normalization using var as input, var_scale as gamma, and updates as beta
        # indices and smooth_scales are not used in this operation
        
        # Calculate mean and variance along the last dimension
        mean = var.mean(dim=-1, keepdim=True)
        variance = var.var(dim=-1, keepdim=True, unbiased=False)
        
        # Normalize
        normalized = (var - mean) / torch.sqrt(variance + self.epsilon)
        
        # Apply scale (gamma) and shift (beta) parameters
        result = normalized * var_scale + updates
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # var shape: [batch_size, sequence_length, hidden_size] = [32, 512, 1024]
    # var_scale (gamma) shape: [hidden_size] = [1024]
    # updates (beta) shape: [hidden_size] = [1024]
    var = torch.randn(32, 512, 1024, dtype=torch.float32)
    var_scale = torch.randn(1024, dtype=torch.float32)
    indices = torch.randint(0, 10, (32, 512, 10), dtype=torch.int64)
    updates = torch.randn(1024, dtype=torch.float32)
    smooth_scales = torch.randn(32, 512, 1024, dtype=torch.float32)
    return [var, var_scale, indices, updates, smooth_scales]

def get_init_inputs():
    # Parameters for Layer Normalization operation
    normalized_shape = 1024  # Size of the last dimension
    epsilon = 1e-5           # Small value to prevent division by zero
    return [normalized_shape, epsilon]