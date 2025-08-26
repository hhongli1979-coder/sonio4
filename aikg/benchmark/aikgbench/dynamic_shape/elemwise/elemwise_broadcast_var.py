import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, target_shape):
        # torch.broadcast_to(input, shape)
        # Broadcasts input to the shape shape.
        # Broadcasting is the process of making tensors with different shapes have compatible shapes for element-wise operations.
        # This operation is commonly used in neural networks for:
        # - Expanding tensors to match dimensions for broadcasting
        # - Creating patterned matrices
        # - Implementing certain attention mechanisms
        return torch.broadcast_to(var, target_shape)


def get_inputs_dyn_list():
    # Broadcasting variation cases with both aligned and non-aligned shapes
    
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape 1x256 broadcasted to 256x4096
    inputs1 = torch.randn(1, 256, dtype=torch.float32)
    target_shape1 = (256, 4096)
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape 1x125 broadcasted to 125x5120
    inputs2 = torch.randn(1, 125, dtype=torch.float32)
    target_shape2 = (125, 5120)
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape 1x512 broadcasted to 512x6144
    inputs3 = torch.randn(1, 512, dtype=torch.float32)
    target_shape3 = (512, 6144)
    
    # Case 4: Large batch size
    # Shape 1x1024 broadcasted to 1024x8192
    inputs4 = torch.randn(1, 1024, dtype=torch.float32)
    target_shape4 = (1024, 8192)
    
    return [
        [inputs1, target_shape1],
        [inputs2, target_shape2],
        [inputs3, target_shape3],
        [inputs4, target_shape4]
    ]


def get_init_inputs():
    # Target shapes for broadcasting - for dynamic shape cases, 
    # this will be determined dynamically in the forward method
    return []