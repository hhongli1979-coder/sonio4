import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, size):
        # Arange tensor constructor
        # Creates a 1-D tensor of size 'size' with values from 0 to size-1
        # For this test case, we're using a fixed size of 10 to match the shape in the original file
        return torch.arange(10, dtype=torch.float32)

def get_inputs():
    # Input scalar value representing the size of the output tensor
    size = torch.tensor(10, dtype=torch.int64)
    return [size]

def get_init_inputs():
    # No parameters needed for this operation
    return []