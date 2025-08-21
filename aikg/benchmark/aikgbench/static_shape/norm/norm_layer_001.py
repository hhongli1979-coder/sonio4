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

    def forward(self, input_tensor, gamma, beta):
        # Layer normalization using input_tensor as input, gamma as scale, and beta as shift
        
        # Calculate mean and variance along the last dimension
        mean = input_tensor.mean(dim=-1, keepdim=True)
        variance = input_tensor.var(dim=-1, keepdim=True, unbiased=False)
        
        # Normalize
        normalized = (input_tensor - mean) / torch.sqrt(variance + self.epsilon)
        
        # Apply scale (gamma) and shift (beta) parameters
        result = normalized * gamma + beta
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # input_tensor shape: [batch_size, sequence_length, hidden_size] = [32, 512, 1024]
    # gamma shape: [hidden_size] = [1024]
    # beta shape: [hidden_size] = [1024]
    input_tensor = torch.randn(32, 512, 1024, dtype=torch.float32)
    gamma = torch.randn(1024, dtype=torch.float32)
    beta = torch.randn(1024, dtype=torch.float32)
    return [input_tensor, gamma, beta]

def get_init_inputs():
    # Parameters for Layer Normalization operation
    normalized_shape = 1024  # Size of the last dimension
    epsilon = 1e-5           # Small value to prevent division by zero
    return [normalized_shape, epsilon]