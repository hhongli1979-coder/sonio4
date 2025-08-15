import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dim=0):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale, indices):
        # Using var_scale and indices as additional tensors to concatenate
        # torch.cat(tensors, dim=0, *, out=None)
        # Concatenates the given sequence of tensors in the given dimension.
        # This operation is commonly used in neural networks for:
        # - Combining feature maps from different sources
        # - Implementing skip connections in ResNet-like architectures
        # - Merging batch dimensions or sequence dimensions
        return torch.cat([var, var_scale, indices], dim=self.dim)

def get_inputs_dyn_list():
    # Cat dim variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (16, 128) (non-aligned)
    inp1_1 = torch.randn(16, 128, dtype=torch.float32)
    inp2_1 = torch.randn(16, 128, dtype=torch.float32)
    inp3_1 = torch.randn(16, 128, dtype=torch.float32)
    
    # Case 2: Small tensor size (16, 128) (aligned)
    inp1_2 = torch.randn(16, 128, dtype=torch.float32)
    inp2_2 = torch.randn(16, 128, dtype=torch.float32)
    inp3_2 = torch.randn(16, 128, dtype=torch.float32)
    
    # Case 3: Medium tensor size (32, 256) (non-aligned)
    inp1_3 = torch.randn(32, 256, dtype=torch.float32)
    inp2_3 = torch.randn(32, 256, dtype=torch.float32)
    inp3_3 = torch.randn(32, 256, dtype=torch.float32)
    
    # Case 4: Medium tensor size (32, 256) (aligned)
    inp1_4 = torch.randn(32, 256, dtype=torch.float32)
    inp2_4 = torch.randn(32, 256, dtype=torch.float32)
    inp3_4 = torch.randn(32, 256, dtype=torch.float32)
    
    # Case 5: Large tensor size (64, 512) (non-aligned)
    inp1_5 = torch.randn(64, 512, dtype=torch.float32)
    inp2_5 = torch.randn(64, 512, dtype=torch.float32)
    inp3_5 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 6: Large tensor size (64, 512) (aligned)
    inp1_6 = torch.randn(64, 512, dtype=torch.float32)
    inp2_6 = torch.randn(64, 512, dtype=torch.float32)
    inp3_6 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 7: Very large tensor size (128, 1024) (non-aligned)
    inp1_7 = torch.randn(128, 1024, dtype=torch.float32)
    inp2_7 = torch.randn(128, 1024, dtype=torch.float32)
    inp3_7 = torch.randn(128, 1024, dtype=torch.float32)
    
    # Case 8: Very large tensor size (128, 1024) (aligned)
    inp1_8 = torch.randn(128, 1024, dtype=torch.float32)
    inp2_8 = torch.randn(128, 1024, dtype=torch.float32)
    inp3_8 = torch.randn(128, 1024, dtype=torch.float32)
    
    return [
        [inp1_1, inp2_1, inp3_1],
        [inp1_2, inp2_2, inp3_2],
        [inp1_3, inp2_3, inp3_3],
        [inp1_4, inp2_4, inp3_4],
        [inp1_5, inp2_5, inp3_5],
        [inp1_6, inp2_6, inp3_6],
        [inp1_7, inp2_7, inp3_7],
        [inp1_8, inp2_8, inp3_8]
    ]

def get_init_inputs():
    # Specific dim value for concatenation
    dim = 0  # Concatenate along the batch dimension
    return [dim]