import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs element-wise scalar multiplication on input tensor.
    """

    def __init__(self, scalar_value=2):
        super(Model, self).__init__()
        self.scalar_value = scalar_value

    def forward(self, x):
        """
        Perform element-wise scalar multiplication on input tensor.

        Args:
            x: Input tensor

        Returns:
            Element-wise product of input tensor and scalar value
        """
        return torch.mul(x, self.scalar_value)


# Model parameters - using the same shape as in test_muls.py
shape = (1000000,)
batch_size = 1  # For element-wise operations, batch size is typically 1
scalar_value = 2  # From test_muls.py OP_PARAM_MULS["varAttr"]


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_muls.py
    """
    # Generate random tensors similar to test_muls.py (range [0, 100])
    input0 = torch.rand(shape) * 100
    return [input0]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For element-wise scalar multiplication, we need the scalar value.
    """
    return [scalar_value]
