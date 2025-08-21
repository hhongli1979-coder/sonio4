import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Softplus activation function operation.
    This operation is commonly used in neural networks for:
    - Smooth approximation to ReLU
    - Used in some probabilistic models
    - Always positive output, similar to ReLU but differentiable everywhere
    
    Formula: output = log(1 + exp(input))
    """
    def __init__(self, beta=1, threshold=20):
        super(Model, self).__init__()
        self.beta = beta
        self.threshold = threshold

    def forward(self, input_tensor):
        # Softplus activation function applied to input_tensor
        result = torch.nn.functional.softplus(input_tensor, beta=self.beta, threshold=self.threshold)
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # Input tensor shape: [batch_size, sequence_length, hidden_size] = [32, 512, 1024]
    input_tensor = torch.randn(32, 512, 1024, dtype=torch.float32)
    return [input_tensor]

def get_init_inputs():
    # Parameters for Softplus activation operation
    beta = 1      # Controls the "sharpness" of the activation
    threshold = 20 # Threshold above which the function becomes linear
    return [beta, threshold]