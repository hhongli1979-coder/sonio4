import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs tanh activation function on input tensor.
    """

    def __init__(self):
        super(Model, self).__init__()
        # For tanh activation, we don't need learnable parameters

    def forward(self, x):
        """
        Apply tanh activation function to input tensor.

        Args:
            x: Input tensor

        Returns:
            Tanh activation of input tensor
        """
        return torch.tanh(x)


# Model parameters - using the same shape as in test_tanh.py
shape = (1000000,)
batch_size = 1  # For element-wise operations, batch size is typically 1


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_tanh.py
    """
    # Generate random tensors similar to test_tanh.py (range [-100, 100])
    input0 = torch.rand(shape) * 200 - 100
    return [input0]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For tanh activation, no specific initialization parameters are needed.
    """
    return []
