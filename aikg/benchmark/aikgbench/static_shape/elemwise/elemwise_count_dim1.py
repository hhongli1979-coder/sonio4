import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, input_tensor, cmp_val):
        # torch.eq(input, other, *, out=None)
        # Computes element-wise equality.
        # Then we count the number of True values along the specified dimension.
        # This operation is commonly used in neural networks for:
        # - Counting elements that meet specific criteria
        # - Computing statistics on boolean masks
        # - Implementing certain counting mechanisms
        condition = (input_tensor == cmp_val)
        return torch.sum(condition, dim=self.dim)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    input_tensor = torch.randn(1024, 4096, dtype=torch.float32)
    cmp_val = torch.tensor(0.5, dtype=torch.float32)  # Value to compare with
    return [input_tensor, cmp_val]


def get_init_inputs():
    # Specific dim value for reduction
    dim = 1  # Count along second dimension (feature dimension)
    return [dim]