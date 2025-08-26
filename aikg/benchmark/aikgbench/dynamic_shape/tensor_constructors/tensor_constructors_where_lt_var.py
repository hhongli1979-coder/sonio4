import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor, threshold, other):
        # Using threshold as second operand for comparison, other as third operand
        condition = input_tensor < threshold
        # torch.where(condition, input, other, *, out=None)
        # Return a tensor of elements selected from either input or other, depending on condition.
        # This operation is commonly used in neural networks for:
        # - Implementing conditional operations
        # - Creating masks for selective updates
        # - Combining tensors based on a condition
        return torch.where(condition, input_tensor, other)


def get_inputs_dyn_list():
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    inp1_1 = torch.randn(256, 4096, dtype=torch.float32)
    inp2_1 = torch.randn(256, 4096, dtype=torch.float32)
    inp3_1 = torch.ones(256, 4096, dtype=torch.float32)  # Using ones as the third operand
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    inp1_2 = torch.randn(125, 5120, dtype=torch.float32)
    inp2_2 = torch.randn(125, 5120, dtype=torch.float32)
    inp3_2 = torch.ones(125, 5120, dtype=torch.float32)  # Using ones as the third operand
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    inp1_3 = torch.randn(512, 6144, dtype=torch.float32)
    inp2_3 = torch.randn(512, 6144, dtype=torch.float32)
    inp3_3 = torch.ones(512, 6144, dtype=torch.float32)  # Using ones as the third operand
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    inp1_4 = torch.randn(1024, 8192, dtype=torch.float32)
    inp2_4 = torch.randn(1024, 8192, dtype=torch.float32)
    inp3_4 = torch.ones(1024, 8192, dtype=torch.float32)  # Using ones as the third operand
    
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