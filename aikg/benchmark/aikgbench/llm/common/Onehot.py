import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs onehot operation.
    """

    def __init__(self, axis=-1, depth=10):
        super(Model, self).__init__()
        self.axis = axis
        self.depth = depth

    def forward(self, x):
        """
        Perform onehot encoding on input tensor.

        Args:
            x: Input tensor (indices)

        Returns:
            Onehot encoded tensor
        """
        # PyTorch one_hot always puts the new axis at the end, so we may need to permute
        onehot = torch.nn.functional.one_hot(x, num_classes=self.depth)
        if self.axis != -1 and self.axis != x.dim():
            # Move the new onehot axis to the desired position
            dims = list(range(onehot.dim()))
            new_axis = self.axis if self.axis >= 0 else x.dim() + 1 + self.axis
            dims = dims[:-1]
            dims.insert(new_axis, onehot.dim() - 1)
            onehot = onehot.permute(*dims)
        return onehot


def get_inputs():
    """
    Generate random input tensors for testing.
    """
    shape0 = (16,)
    input0 = torch.randint(0, 10, shape0, dtype=torch.int64)
    return [input0]


def get_init_inputs():
    return [-1, 10]
