import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs cumulative sum operation.
    """

    def __init__(self, dim=1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x):
        """
        Perform cumulative sum operation on input tensor.

        Args:
            x: Input tensor

        Returns:
            Cumulative sum tensor along the specified dimension
        """
        return torch.cumsum(x, dim=self.dim)


# Model parameters - using the same parameters as in test_cumsum.py
# Default parameters for cumsum operation
default_params = {
    'dim': 1,  # Default axis/dimension for cumsum
    'shape': (28, 32, 4096),  # Default tensor shape
    'dtype': torch.float16  # Default data type
}

# Supported axes for cumsum operation
supported_axes = [0, 1, 2]  # For 3D tensor (28, 32, 4096)


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_cumsum.py
    """
    # Use default parameters from test_cumsum.py
    shape = default_params['shape']
    dtype = default_params['dtype']

    # Generate random tensor similar to test_cumsum.py
    input0 = torch.randn(shape, dtype=dtype)
    return [input0]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For cumsum operation, we need the dimension/axis.
    """
    return [default_params['dim']]  # Default dimension (axis=1)
