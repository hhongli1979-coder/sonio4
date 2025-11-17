import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs fill operation with mask.
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, value):
        """
        Perform fill operation on input tensor.

        Args:
            x: Input tensor to be filled
            value: Value to fill with

        Returns:
            Filled tensor
        """
        return torch.full_like(x, value.item())


# Model parameters - using the same parameters as in test_fill.py
# Default parameters for fill operation
default_params = {
    'with_mask': True,  # Default to use mask
    'value': -10000,    # Default fill value
    'shape': (5, 5),    # Default tensor shape
    'dtype': torch.float16  # Default data type
}

# Supported fill values for testing
supported_values = [-10000, 10000]


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_fill.py
    """
    # Use default parameters from test_fill.py
    shape = default_params['shape']
    dtype = default_params['dtype']

    # Generate input tensor similar to test_fill.py
    input0 = torch.rand(shape).to(dtype)

    # Generate fill value
    input1 = torch.tensor([default_params['value']], dtype=dtype)

    return [input0, input1]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For fill operation, no parameters needed.
    """
    return []
