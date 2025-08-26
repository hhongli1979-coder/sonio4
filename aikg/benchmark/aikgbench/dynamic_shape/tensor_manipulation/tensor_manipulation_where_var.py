import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale):
        # torch.where(condition, input, other, *, out=None)
        # Return a tensor of elements selected from either input or other, depending on condition.
        # This operation is commonly used in neural networks for:
        # - Implementing conditional operations
        # - Creating masks for selective updates
        # - Combining tensors based on a condition
        condition = var > 0
        return torch.where(condition, var, var_scale)

def get_inputs_dyn_list():
    # Where variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (64, 128) (non-aligned)
    inp1_1 = torch.randn(64, 128, dtype=torch.float32)
    inp2_1 = torch.randn(64, 128, dtype=torch.float32)
    
    # Case 2: Small tensor size (64, 128) (aligned)
    inp1_2 = torch.randn(64, 128, dtype=torch.float32)
    inp2_2 = torch.randn(64, 128, dtype=torch.float32)
    
    # Case 3: Medium tensor size (128, 256) (non-aligned)
    inp1_3 = torch.randn(128, 256, dtype=torch.float32)
    inp2_3 = torch.randn(128, 256, dtype=torch.float32)
    
    # Case 4: Medium tensor size (128, 256) (aligned)
    inp1_4 = torch.randn(128, 256, dtype=torch.float32)
    inp2_4 = torch.randn(128, 256, dtype=torch.float32)
    
    # Case 5: Large tensor size (256, 512) (non-aligned)
    inp1_5 = torch.randn(256, 512, dtype=torch.float32)
    inp2_5 = torch.randn(256, 512, dtype=torch.float32)
    
    # Case 6: Large tensor size (256, 512) (aligned)
    inp1_6 = torch.randn(256, 512, dtype=torch.float32)
    inp2_6 = torch.randn(256, 512, dtype=torch.float32)
    
    # Case 7: Very large tensor size (512, 1024) (non-aligned)
    inp1_7 = torch.randn(512, 1024, dtype=torch.float32)
    inp2_7 = torch.randn(512, 1024, dtype=torch.float32)
    
    # Case 8: Very large tensor size (512, 1024) (aligned)
    inp1_8 = torch.randn(512, 1024, dtype=torch.float32)
    inp2_8 = torch.randn(512, 1024, dtype=torch.float32)
    
    # Case 9: Extreme tensor size (1024, 2048) (non-aligned)
    inp1_9 = torch.randn(1024, 2048, dtype=torch.float32)
    inp2_9 = torch.randn(1024, 2048, dtype=torch.float32)
    
    # Case 10: Extreme tensor size (1024, 2048) (aligned)
    inp1_10 = torch.randn(1024, 2048, dtype=torch.float32)
    inp2_10 = torch.randn(1024, 2048, dtype=torch.float32)
    
    return [
        [inp1_1, inp2_1],
        [inp1_2, inp2_2],
        [inp1_3, inp2_3],
        [inp1_4, inp2_4],
        [inp1_5, inp2_5],
        [inp1_6, inp2_6],
        [inp1_7, inp2_7],
        [inp1_8, inp2_8],
        [inp1_9, inp2_9],
        [inp1_10, inp2_10]
    ]

def get_init_inputs():
    # No parameters needed for where
    return []