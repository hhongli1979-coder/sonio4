import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, shape=None):
        super(Model, self).__init__()
        self.shape = shape

    def forward(self, input_tensor):
        # torch.view(input, shape)
        # Returns a new tensor with the same data as the input tensor but of a different shape.
        # This operation is commonly used in neural networks for:
        # - Reshaping tensors for compatibility with other operations
        # - Changing tensor layouts for specific computations
        # - Flattening or unflattening tensors
        return input_tensor.view(self.shape)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # View reshapes to (64, 64, 1024)
    input_tensor = torch.randn(1024, 4096, dtype=torch.float32)
    return [input_tensor]


def get_init_inputs():
    # Specific shape for view
    # Reshape to (64, 64, 1024)
    shape = (64, 64, 1024)
    return [shape]