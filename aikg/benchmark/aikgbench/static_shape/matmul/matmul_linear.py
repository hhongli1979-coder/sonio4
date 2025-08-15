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

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Linear transformation: var @ var_scale^T
        # indices, updates, and smooth_scales are not used in this operation
        
        # Transpose weight matrix if needed
        weight = var_scale.t() if self.transpose_b else var_scale
        
        # Perform matrix multiplication
        result = torch.matmul(var, weight)
        
        # Add bias if needed (using updates as bias)
        if self.has_bias:
            result = result + updates
            
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # var (input) shape: [batch_size, input_features] = [32, 4096]
    # var_scale (weight) shape: [input_features, output_features] = [4096, 2048]
    # updates (bias) shape: [output_features] = [2048]
    var = torch.randn(32, 4096, dtype=torch.float32)
    var_scale = torch.randn(4096, 2048, dtype=torch.float32)
    indices = torch.randint(0, 10, (32, 10), dtype=torch.int64)
    updates = torch.randn(2048, dtype=torch.float32)
    smooth_scales = torch.randn(32, 2048, dtype=torch.float32)
    return [var, var_scale, indices, updates, smooth_scales]

def get_init_inputs():
    # Parameters for Linear operation
    params = {
        'has_bias': False,     # Whether to include bias term
        'transpose_b': False   # Whether to transpose the weight matrix
    }
    return []