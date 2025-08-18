import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs data type casting on input tensor.
    """

    def __init__(self, output_dtype=torch.float32):
        super(Model, self).__init__()
        self.output_dtype = output_dtype

    def forward(self, x):
        """
        Perform data type casting on input tensor.

        Args:
            x: Input tensor

        Returns:
            Input tensor cast to the specified output data type
        """
        return x.type(self.output_dtype)


# Model parameters - using the same shape as in test_cast.py
shape = (10000,)
batch_size = 1  # For element-wise operations, batch size is typically 1


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_cast.py
    """
    # Generate random tensors similar to test_cast.py (range [-5, 5])
    input0 = torch.rand(shape) * 10 - 5
    return [input0]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For data type casting, we need the target output data type.
    Default to float16.
    """
    return [torch.float16]
