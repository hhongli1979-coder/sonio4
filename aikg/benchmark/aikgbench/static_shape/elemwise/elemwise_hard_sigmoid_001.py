import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Hard Sigmoid activation function operation.
    This operation is commonly used in neural networks for:
    - Efficient activation function for mobile and edge devices
    - Used in MobileNetV3 and other efficient architectures
    - Provides a piecewise linear approximation to Sigmoid
    
    Formula: output = relu6(input + 3) / 6
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Hard Sigmoid activation function applied to var
        # var_scale, indices, updates, and smooth_scales are not used in this operation
        result = torch.nn.functional.hardsigmoid(var)
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # Input tensor shape: [batch_size, sequence_length, hidden_size] = [32, 512, 1024]
    var = torch.randn(32, 512, 1024, dtype=torch.float32)
    var_scale = torch.randn(32, 512, 1024, dtype=torch.float32)
    indices = torch.randint(0, 10, (32, 512, 10), dtype=torch.int64)
    updates = torch.randn(32, 512, 1024, dtype=torch.float32)
    smooth_scales = torch.randn(32, 512, 1024, dtype=torch.float32)
    return [var, var_scale, indices, updates, smooth_scales]

def get_init_inputs():
    # No parameters for Hard Sigmoid activation operation
    return []