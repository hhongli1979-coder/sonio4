import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs view operation.
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x):
        """
        Perform view operation on input tensor.

        Args:
            x: Input tensor

        Returns:
            Reshaped tensor
        """
        # Reshape to 2D
        return x.view(2, -1)


def get_inputs():
    """
    Generate random input tensors for testing.
    """
    x = torch.rand(2, 64, dtype=torch.float16)
    return [x]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    return []
