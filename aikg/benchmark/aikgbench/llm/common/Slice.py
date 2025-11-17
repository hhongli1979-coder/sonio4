import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs slice operation.
    """

    def __init__(self, offsets, size):
        super(Model, self).__init__()
        self.offsets = offsets
        self.size = size

    def forward(self, x):
        """
        Slice the input tensor according to offsets and size.

        Args:
            x: Input tensor

        Returns:
            Sliced tensor
        """
        return x[self.offsets[0]:self.offsets[0]+self.size[0],
                 self.offsets[1]:self.offsets[1]+self.size[1]]


def get_inputs():
    """
    Generate random input tensors for testing.
    """
    return [torch.randn(32, 128).half()]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    return [[2, 8], [10, 100]]
