import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs element-wise equality comparison between two tensors.
    """

    def __init__(self):
        super(Model, self).__init__()
        # For element-wise equality comparison, we don't need learnable parameters

    def forward(self, x, y):
        """
        Perform element-wise equality comparison between two tensors.

        Args:
            x: First input tensor
            y: Second input tensor

        Returns:
            Boolean tensor indicating element-wise equality (converted to int8)
        """
        return torch.eq(x, y).int().to(torch.int8)


# Model parameters - using the same shape as in test_equal.py
shape = (8, 6)
batch_size = 1  # For element-wise operations, batch size is typically 1


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_equal.py
    """
    # Generate random tensors similar to test_equal.py (range [0, 100])
    input0 = torch.rand(shape) * 100
    input1 = torch.rand(shape) * 100
    return [input0, input1]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For element-wise equality comparison, no specific initialization parameters are needed.
    """
    return []
