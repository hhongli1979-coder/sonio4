import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, num_groups):
        super(Model, self).__init__()
        self.num_groups = num_groups

    def forward(self, inp):
        # torch.nn.functional.group_norm(input, num_groups, weight=None, bias=None, eps=1e-05)
        # Applies Group Normalization over a mini-batch of inputs.
        # Group normalization is commonly used in neural networks for:
        # - Normalizing activations in convolutional networks
        # - Providing an alternative to batch normalization
        # - Improving training stability
        
        # Create weight and bias tensors with the correct shape
        # The shape should match the channel dimension (inp.shape[1])
        weight = torch.ones(inp.shape[1], dtype=inp.dtype, device=inp.device)
        bias = torch.zeros(inp.shape[1], dtype=inp.dtype, device=inp.device)
        
        return torch.nn.functional.group_norm(inp, self.num_groups, weight, bias)

def get_inputs_dyn_list():
    # Group normalization variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (8, 8, 512) (non-aligned)
    inp1 = torch.randn(8, 8, 512, dtype=torch.float32)
    
    # Case 2: Small tensor size (8, 8, 512) (aligned)
    inp2 = torch.randn(8, 8, 512, dtype=torch.float32)
    
    # Case 3: Medium tensor size (16, 16, 1024) (non-aligned)
    inp3 = torch.randn(16, 16, 1024, dtype=torch.float32)
    
    # Case 4: Medium tensor size (16, 16, 1024) (aligned)
    inp4 = torch.randn(16, 16, 1024, dtype=torch.float32)
    
    # Case 5: Large tensor size (32, 32, 2048) (non-aligned)
    inp5 = torch.randn(32, 32, 2048, dtype=torch.float32)
    
    # Case 6: Large tensor size (32, 32, 2048) (aligned)
    inp6 = torch.randn(32, 32, 2048, dtype=torch.float32)
    
    # Case 7: Very large tensor size (64, 64, 4096) (non-aligned)
    inp7 = torch.randn(64, 64, 4096, dtype=torch.float32)
    
    # Case 8: Very large tensor size (64, 64, 4096) (aligned)
    inp8 = torch.randn(64, 64, 4096, dtype=torch.float32)
    
    # Case 9: Extreme tensor size (128, 128, 8192) (non-aligned)
    inp9 = torch.randn(128, 128, 8192, dtype=torch.float32)
    
    # Case 10: Extreme tensor size (128, 128, 8192) (aligned)
    inp10 = torch.randn(128, 128, 8192, dtype=torch.float32)
    
    return [
        [inp1],
        [inp2],
        [inp3],
        [inp4],
        [inp5],
        [inp6],
        [inp7],
        [inp8],
        [inp9],
        [inp10]
    ]

def get_init_inputs():
    # Parameters for group_norm
    num_groups = 4  # Using a fixed number of groups for all cases
    return [num_groups]