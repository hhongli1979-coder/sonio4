import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs gather operation along a specified axis.
    """

    def __init__(self):
        super(Model, self).__init__()
        self.axis = 1

    def forward(self, x, indices):
        """
        Perform gather operation on input tensor using indices along the specified axis.

        Args:
            x: Input tensor to gather from
            indices: Indices tensor

        Returns:
            Gathered tensor
        """
        return torch.gather(x, dim=self.axis, index=indices)


# Model parameters - using the same parameters as in test_gather.py
# Default parameters for gather operation
default_params = {
    'axis': 1,  # Default axis for gather
    'input_shape': (3, 5),  # Default input tensor shape
    'indices_shape': (3, 4),  # Default indices tensor shape
    'dtype': torch.float16,  # Default data type
    'indices_dtype': torch.int64  # Default indices data type
}


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_gather.py
    """
    # Use default parameters from test_gather.py
    input_shape = default_params['input_shape']
    indices_shape = default_params['indices_shape']
    dtype = default_params['dtype']
    indices_dtype = default_params['indices_dtype']

    # Generate input tensor
    input0 = torch.randn(input_shape, dtype=dtype)
    # Generate indices tensor (values in range [0, input_shape[axis]))
    input1 = torch.randint(
        0, input_shape[1], indices_shape, dtype=indices_dtype)
    return [input0, input1]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For gather operation, no parameters needed.
    """
    return []
