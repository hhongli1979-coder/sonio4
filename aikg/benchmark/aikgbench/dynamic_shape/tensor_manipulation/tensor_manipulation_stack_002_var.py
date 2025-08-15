import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dim=1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale):
        # torch.stack(tensors, dim=0, *, out=None)
        # Concatenates a sequence of tensors along a new dimension.
        # This is a stack operation along dimension 1 (new feature dimension).
        # Stack operations are commonly used in neural networks for:
        # - Combining multiple feature maps into a new dimension
        # - Creating batch dimensions
        # - Implementing certain attention mechanisms
        return torch.stack([var, var_scale], dim=self.dim)

def get_inputs_dyn_list():
    # Stack variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (64, 512) (non-aligned)
    inp1_1 = torch.randn(64, 512, dtype=torch.float32)
    inp2_1 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 2: Small tensor size (64, 512) (aligned)
    inp1_2 = torch.randn(64, 512, dtype=torch.float32)
    inp2_2 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 3: Medium tensor size (128, 1024) (non-aligned)
    inp1_3 = torch.randn(128, 1024, dtype=torch.float32)
    inp2_3 = torch.randn(128, 1024, dtype=torch.float32)
    
    # Case 4: Medium tensor size (128, 1024) (aligned)
    inp1_4 = torch.randn(128, 1024, dtype=torch.float32)
    inp2_4 = torch.randn(128, 1024, dtype=torch.float32)
    
    # Case 5: Large tensor size (256, 2048) (non-aligned)
    inp1_5 = torch.randn(256, 2048, dtype=torch.float32)
    inp2_5 = torch.randn(256, 2048, dtype=torch.float32)
    
    # Case 6: Large tensor size (256, 2048) (aligned)
    inp1_6 = torch.randn(256, 2048, dtype=torch.float32)
    inp2_6 = torch.randn(256, 2048, dtype=torch.float32)
    
    # Case 7: Very large tensor size (512, 4096) (non-aligned)
    inp1_7 = torch.randn(512, 4096, dtype=torch.float32)
    inp2_7 = torch.randn(512, 4096, dtype=torch.float32)
    
    # Case 8: Very large tensor size (512, 4096) (aligned)
    inp1_8 = torch.randn(512, 4096, dtype=torch.float32)
    inp2_8 = torch.randn(512, 4096, dtype=torch.float32)
    
    return [
        [inp1_1, inp2_1],
        [inp1_2, inp2_2],
        [inp1_3, inp2_3],
        [inp1_4, inp2_4],
        [inp1_5, inp2_5],
        [inp1_6, inp2_6],
        [inp1_7, inp2_7],
        [inp1_8, inp2_8]
    ]

def get_init_inputs():
    # Parameters needed for stack
    dim = 1  # Stack dimension
    return [dim]