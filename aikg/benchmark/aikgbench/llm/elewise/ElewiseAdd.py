import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs element-wise addition between two tensors.
    """

    def __init__(self):
        super(Model, self).__init__()
        # For element-wise addition, we don't need learnable parameters
        # The addition will be performed between two input tensors

    def forward(self, x, y):
        """
        Perform element-wise addition between two tensors.

        Args:
            x: First input tensor
            y: Second input tensor

        Returns:
            Element-wise sum of x and y
        """
        return torch.add(x, y)


# Model parameters - using the same shape as in test_add.py
shape = (1000000,)
batch_size = 1  # For element-wise operations, batch size is typically 1


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_add.py
    """
    # Generate random tensors similar to test_add.py
    input0 = torch.rand(shape)
    input1 = torch.rand(shape)
    return [input0, input1]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For element-wise addition, no specific initialization parameters are needed.
    """
    return []
