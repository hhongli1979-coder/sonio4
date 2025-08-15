import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale, indices):
        # torch.vstack(tensors, *, out=None)
        # Stack tensors in sequence vertically (row wise).
        # This is equivalent to concatenation along the first axis for 1-D tensors,
        # and along the first axis for 2-D tensors.
        # Vertical stacking is commonly used in neural networks for:
        # - Combining batch samples
        # - Creating deeper layers
        tensors = [var, var_scale, indices]
        return torch.vstack(tensors)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # Creating 3 tensors to vstack
    tensor1 = torch.randn(1024, 4096, dtype=torch.float32)
    tensor2 = torch.randn(1024, 4096, dtype=torch.float32)
    tensor3 = torch.randn(1024, 4096, dtype=torch.float32)
    
    # Return 3 tensors to match forward method parameters
    return [tensor1, tensor2, tensor3]


def get_init_inputs():
    # No parameters needed for vstack
    # Extract params
    return []