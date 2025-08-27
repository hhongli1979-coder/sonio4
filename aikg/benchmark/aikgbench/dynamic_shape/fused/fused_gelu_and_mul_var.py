import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y):
        # Fused operation: gelu_and_mul
        # Computes gelu(x) * y in a single operation
        # This is more efficient than computing gelu and mul separately
        # GeLU (Gaussian Error Linear Unit) is an activation function commonly used in transformer models.
        # The fused operation combines the activation with element-wise multiplication,
        # which is often used in feed-forward networks of transformers.
        gelu_x = torch.nn.functional.gelu(x)
        return torch.mul(gelu_x, y)


def get_inputs_dyn_list():
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    x1 = torch.randn(256, 4096, dtype=torch.float32)
    y1 = torch.randn(256, 4096, dtype=torch.float32)
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    x2 = torch.randn(125, 5120, dtype=torch.float32)
    y2 = torch.randn(125, 5120, dtype=torch.float32)
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    x3 = torch.randn(512, 6144, dtype=torch.float32)
    y3 = torch.randn(512, 6144, dtype=torch.float32)
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    x4 = torch.randn(1024, 8192, dtype=torch.float32)
    y4 = torch.randn(1024, 8192, dtype=torch.float32)
    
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