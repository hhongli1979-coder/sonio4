import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=0):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, indices):
        # IndexSelect operation
        # This operation is commonly used in neural networks for:
        # - Selecting specific elements from a tensor along a dimension
        # - Used in embedding lookups and gather operations
        # - Implementing sparse operations
        
        # Perform index selection
        result = torch.index_select(var, self.dim, indices)
        
        return result


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    var1 = torch.randn(16, 512, dtype=torch.float32)
    indices1 = torch.tensor([0, 2, 4], dtype=torch.int64)
    
    # Case 2: Standard large model shapes
    var2 = torch.randn(32, 1024, dtype=torch.float32)
    indices2 = torch.randint(0, 1024, (512,), dtype=torch.int64)
    
    # Case 3: Large shapes
    var3 = torch.randn(64, 2048, dtype=torch.float32)
    indices3 = torch.randint(0, 2048, (1024,), dtype=torch.int64)
    
    # Case 4: Non-16-aligned shapes
    var4 = torch.randn(25, 768, dtype=torch.float32)
    indices4 = torch.randint(0, 768, (384,), dtype=torch.int64)
    
    return [
        [var1, indices1],  # Case 1 inputs
        [var2, indices2],  # Case 2 inputs
        [var3, indices3],  # Case 3 inputs
        [var4, indices4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Parameters for IndexSelect operation
    dim = 1  # Dimension along which to select indices
    return [dim]