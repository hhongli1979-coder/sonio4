import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dims=(1, 2)):
        super(Model, self).__init__()
        self.dims = dims

    def forward(self, input_tensor):
        # torch.tile(input, dims)
        # Constructs a tensor by repeating the input tensor along specified dimensions.
        # This operation is commonly used in neural networks for:
        # - Expanding tensors to match dimensions for broadcasting
        # - Creating patterned matrices
        # - Implementing certain attention mechanisms
        return torch.tile(input_tensor, self.dims)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 2048) represents half of a typical feature dimension
    # Tiling along the second dimension gives us (1024, 4096)
    input_tensor = torch.randn(1024, 2048, dtype=torch.float32)
    return [input_tensor]


def get_init_inputs():
    # Parameters needed for tile
    dims = (1, 2)  # Tile dimensions
    return [dims]