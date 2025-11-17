import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs concatenation of input tensors.
    """

    def __init__(self, concat_dim):
        super(Model, self).__init__()
        self.concat_dim = concat_dim

    def forward(self, x, y):
        """
        Perform concatenation of two input tensors.

        Args:
            x: First input tensor
            y: Second input tensor

        Returns:
            Concatenated tensor along the specified dimension
        """
        return torch.cat((x, y), dim=self.concat_dim)


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with float16 data type as tested in test_concat.py
    """
    # Use float16 test case
    shape1 = (28, 32, 4096)
    shape2 = (28, 64, 4096)

    # Generate random tensors similar to test_concat.py
    input0 = torch.randn(shape1, dtype=torch.float16)
    input1 = torch.randn(shape2, dtype=torch.float16)
    return [input0, input1]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For concatenation, we need the concatenation dimension.
    Default to 1 (second dimension) as in test_concat.py.
    """
    return [1]  # Default concatenation dimension (dim=1)
