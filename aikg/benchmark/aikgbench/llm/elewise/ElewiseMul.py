import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs element-wise multiplication between two tensors.
    """

    def __init__(self):
        super(Model, self).__init__()
        # For element-wise multiplication, we don't need learnable parameters
        # The multiplication will be performed between two input tensors

    def forward(self, x, y):
        """
        Perform element-wise multiplication between two tensors.

        Args:
            x: First input tensor
            y: Second input tensor

        Returns:
            Element-wise product of x and y
        """
        return torch.mul(x, y)


# Model parameters - using the same shape as in test_mul.py
shape = (1000000,)
batch_size = 1  # For element-wise operations, batch size is typically 1


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_mul.py
    """
    # Generate random tensors similar to test_mul.py (range [0, 100])
    input0 = torch.rand(shape) * 100
    input1 = torch.rand(shape) * 100
    return [input0, input1]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For element-wise multiplication, no specific initialization parameters are needed.
    """
    return []
