import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, size):
        # Arange tensor constructor
        # Creates a 1-D tensor of size 'size' with values from 0 to size-1
        return torch.arange(size, dtype=torch.float32)


def get_inputs_dyn_list():
    # Case 1: Small size
    var1 = torch.tensor(16, dtype=torch.int64)
    
    # Case 2: Medium size
    var2 = torch.tensor(256, dtype=torch.int64)
    
    # Case 3: Large size
    var3 = torch.tensor(1024, dtype=torch.int64)
    
    # Case 4: Non-16-aligned size
    var4 = torch.tensor(125, dtype=torch.int64)
    
    return [
        [var1],  # Case 1 inputs
        [var2],  # Case 2 inputs
        [var3],  # Case 3 inputs
        [var4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for this operation
    return []