import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs split operation.
    """

    def __init__(self, split_dim, split_num):
        super(Model, self).__init__()
        self.split_dim = split_dim
        self.split_num = split_num

    def forward(self, x):
        """
        Split the input tensor into chunks.

        Args:
            x: Input tensor

        Returns:
            List of split tensors
        """
        return torch.chunk(x, chunks=self.split_num, dim=self.split_dim)


def get_inputs():
    """
    Generate random input tensors for testing.
    """
    return [torch.rand(4096, 22016).half()]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    return [-1, 2]
