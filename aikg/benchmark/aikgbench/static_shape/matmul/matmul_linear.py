import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Matrix multiplication operation that performs linear transformation.
    This operation is commonly used in neural networks for:
    - Fully connected layers in neural networks
    - Projection layers in transformers
    - Used in virtually all neural network architectures
    
    Formula: output = input @ weight^T + bias (if has_bias=True)
    """
    def __init__(self, has_bias=False, transpose_b=False):
        super(Model, self).__init__()
        self.has_bias = has_bias
        self.transpose_b = transpose_b

    def forward(self, input_tensor, weight, bias=None):
        # Linear transformation: input_tensor @ weight^T
        
        # Transpose weight matrix if needed
        weight_matrix = weight.t() if self.transpose_b else weight
        
        # Perform matrix multiplication
        result = torch.matmul(input_tensor, weight_matrix)
        
        # Add bias if needed
        if self.has_bias and bias is not None:
            result = result + bias
            
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # input_tensor shape: [batch_size, input_features] = [32, 4096]
    # weight shape: [input_features, output_features] = [4096, 2048]
    # bias shape: [output_features] = [2048]
    input_tensor = torch.randn(32, 4096, dtype=torch.float32)
    weight = torch.randn(4096, 2048, dtype=torch.float32)
    bias = torch.randn(2048, dtype=torch.float32)
    return [input_tensor, weight, bias]

def get_init_inputs():
    # Parameters for Linear operation
    has_bias = False     # Whether to include bias term
    transpose_b = False   # Whether to transpose the weight matrix
    return [has_bias, transpose_b]