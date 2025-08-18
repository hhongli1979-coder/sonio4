import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs element-wise real division between two tensors.
    """

    def __init__(self):
        super(Model, self).__init__()
        # For element-wise division, we don't need learnable parameters

    def forward(self, x, y):
        """
        Perform element-wise real division between two tensors.

        Args:
            x: First input tensor (dividend)
            y: Second input tensor (divisor)

        Returns:
            Element-wise quotient of x divided by y
        """
        return torch.div(x, y)


# Model parameters - using the same shape as in test_real_div.py
shape = (1000000,)
batch_size = 1  # For element-wise operations, batch size is typically 1


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_real_div.py
    """
    # Generate random tensors similar to test_real_div.py (range [0, 100])
    input0 = torch.rand(shape) * 100
    input1 = torch.rand(shape) * 100
    # Avoid division by zero by replacing zeros with small values
    input1 = torch.where(input1 == 0, torch.tensor(2**(-4)), input1)
    return [input0, input1]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For element-wise division, no specific initialization parameters are needed.
    """
    return []
