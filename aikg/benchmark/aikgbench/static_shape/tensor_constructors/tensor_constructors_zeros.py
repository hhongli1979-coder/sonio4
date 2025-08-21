import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor):
        # Zeros tensor constructor
        # Creates a tensor of zeros with the same shape as the input tensor
        return torch.zeros_like(input_tensor)

def get_inputs():
    # Input tensor with shape (3, 4)
    input_tensor = torch.randn(3, 4, dtype=torch.float32)
    return [input_tensor]

def get_init_inputs():
    # No parameters needed for this operation
    return []