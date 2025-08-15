import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as the second operand (y)
        y = var_scale
        
        # Fused operation: gelu_and_mul
        # Computes gelu(x) * y in a single operation
        # This is more efficient than computing gelu and mul separately
        # GeLU (Gaussian Error Linear Unit) is an activation function commonly used in transformer models.
        # The fused operation combines the activation with element-wise multiplication,
        # which is often used in feed-forward networks of transformers.
        gelu_x = torch.nn.functional.gelu(x)
        return torch.mul(gelu_x, y)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    x1 = torch.randn(256, 1024, dtype=torch.float32)
    y1 = torch.randn(256, 1024, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    x2 = torch.randn(1024, 4096, dtype=torch.float32)
    y2 = torch.randn(1024, 4096, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    x3 = torch.randn(2048, 8192, dtype=torch.float32)
    y3 = torch.randn(2048, 8192, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    x4 = torch.randn(125, 3072, dtype=torch.float32)
    y4 = torch.randn(125, 3072, dtype=torch.float32)
    
    return [
        [x1, y1],  # Case 1 inputs
        [x2, y2],  # Case 2 inputs
        [x3, y3],  # Case 3 inputs
        [x4, y4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for gelu_and_mul
    # Extract params
    return []