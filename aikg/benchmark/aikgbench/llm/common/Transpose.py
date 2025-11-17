import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs transpose operation.
    """

    def __init__(self, perm):
        super(Model, self).__init__()
        self.perm = perm

    def forward(self, x):
        """
        Transpose the input tensor according to perm.

        Args:
            x: Input tensor

        Returns:
            Transposed tensor
        """
        return x.permute(*self.perm)


def get_inputs():
    """
    Generate random input tensors for testing.
    """
    return [torch.randn(32, 128).half()]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    return [[1, 0]]
