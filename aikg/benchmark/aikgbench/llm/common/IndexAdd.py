import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs index add operation.
    """

    def __init__(self, index_type, axis):
        super(Model, self).__init__()
        self.index_type = index_type
        self.axis = axis

    def forward(self, x, indices, values, alpha):
        """
        Perform index add operation on input tensor.

        Args:
            x: Input tensor to be modified
            indices: Indices tensor
            values: Values tensor to add
            alpha: Alpha scaling factor

        Returns:
            Modified tensor
        """
        if self.index_type == 1:
            cloned_x = x.clone()
            cloned_x.index_add_(self.axis, indices, values, alpha=alpha.item())
            return cloned_x

        return x


def get_inputs():
    """
    Generate random input tensors for testing.
    Based on test_index_add.py
    """
    axis = 0
    n, k = 1024, 4096
    num_indices = 90
    shape0 = (n, k)
    shape1 = (num_indices,)
    shape2 = (num_indices, k)
    shape3 = (1,)

    input0 = torch.rand(shape0, dtype=torch.half)
    input1 = torch.arange(num_indices, dtype=torch.int32)
    input2 = torch.rand(shape2, dtype=torch.half)
    input3 = torch.rand(shape3, dtype=torch.half)

    return [input0, input1, input2, input3]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    Based on test_index_add.py parameters
    """
    return [1, 0]  # indexType=1, axis=0
