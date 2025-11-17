import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs sort operation (top-k).
    """

    def __init__(self, num):
        super(Model, self).__init__()
        self.num = num

    def forward(self, x):
        """
        Perform top-k operation on the input tensor.

        Args:
            x: Input tensor

        Returns:
            values: Top-k values
            indices: Top-k indices
        """
        values, indices = torch.topk(x, k=self.num, largest=True)
        return values, indices.int()


def get_inputs():
    """
    Generate random input tensors for testing.
    """
    return [torch.randint(-65504, 65504, (10, 22, 4096)).float().half()]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    return [1000]  # 减少到1000，确保不超过最后一个维度
