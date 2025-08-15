import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as second operand for comparison, indices as third operand
        condition = var < var_scale
        # torch.where(condition, input, other, *, out=None)
        # Return a tensor of elements selected from either input or other, depending on condition.
        # This operation is commonly used in neural networks for:
        # - Implementing conditional operations
        # - Creating masks for selective updates
        # - Combining tensors based on a condition
        return torch.where(condition, var, indices)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    inp1_1 = torch.randn(256, 1024, dtype=torch.float32)
    inp2_1 = torch.randn(256, 1024, dtype=torch.float32)
    inp3_1 = torch.ones(256, 1024, dtype=torch.float32)  # Using ones as the third operand
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inp1_2 = torch.randn(1024, 4096, dtype=torch.float32)
    inp2_2 = torch.randn(1024, 4096, dtype=torch.float32)
    inp3_2 = torch.ones(1024, 4096, dtype=torch.float32)  # Using ones as the third operand
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    inp1_3 = torch.randn(2048, 8192, dtype=torch.float32)
    inp2_3 = torch.randn(2048, 8192, dtype=torch.float32)
    inp3_3 = torch.ones(2048, 8192, dtype=torch.float32)  # Using ones as the third operand
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    inp1_4 = torch.randn(125, 3072, dtype=torch.float32)
    inp2_4 = torch.randn(125, 3072, dtype=torch.float32)
    inp3_4 = torch.ones(125, 3072, dtype=torch.float32)  # Using ones as the third operand
    
    return [
        [inp1_1, inp2_1, inp3_1],  # Case 1 inputs
        [inp1_2, inp2_2, inp3_2],  # Case 2 inputs
        [inp1_3, inp2_3, inp3_3],  # Case 3 inputs
        [inp1_4, inp2_4, inp3_4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for where
    # Extract params
    return []