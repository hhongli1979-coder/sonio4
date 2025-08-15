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
    
    # Case 1: Small tensor size 1x15 broadcasted to 15x15 (non-aligned)
    inputs1 = torch.randn(1, 15, dtype=torch.float32)
    target_shape1 = (15, 15)
    
    # Case 2: Small tensor size 1x31 broadcasted to 31x31 (non-aligned)
    inputs2 = torch.randn(1, 31, dtype=torch.float32)
    target_shape2 = (31, 31)
    
    # Case 3: Small tensor size 1x32 broadcasted to 32x32 (aligned)
    inputs3 = torch.randn(1, 32, dtype=torch.float32)
    target_shape3 = (32, 32)
    
    # Case 4: Medium tensor size 1x127 broadcasted to 127x127 (non-aligned)
    inputs4 = torch.randn(1, 127, dtype=torch.float32)
    target_shape4 = (127, 127)
    
    # Case 5: Medium tensor size 1x128 broadcasted to 128x128 (aligned)
    inputs5 = torch.randn(1, 128, dtype=torch.float32)
    target_shape5 = (128, 128)
    
    # Case 6: Large tensor size 1x511 broadcasted to 511x511 (non-aligned)
    inputs6 = torch.randn(1, 511, dtype=torch.float32)
    target_shape6 = (511, 511)
    
    # Case 7: Large tensor size 1x512 broadcasted to 512x512 (aligned)
    inputs7 = torch.randn(1, 512, dtype=torch.float32)
    target_shape7 = (512, 512)
    
    # Case 8: Very large tensor size 1x1023 broadcasted to 1023x1023 (non-aligned)
    inputs8 = torch.randn(1, 1023, dtype=torch.float32)
    target_shape8 = (1023, 1023)
    
    # Case 9: Very large tensor size 1x1024 broadcasted to 1024x1024 (aligned)
    inputs9 = torch.randn(1, 1024, dtype=torch.float32)
    target_shape9 = (1024, 1024)
    
    # Case 10: Extreme tensor size 1x4095 broadcasted to 4095x4095 (non-aligned)
    inputs10 = torch.randn(1, 4095, dtype=torch.float32)
    target_shape10 = (4095, 4095)
    
    return [
        [inputs1, target_shape1],
        [inputs2, target_shape2],
        [inputs3, target_shape3],
        [inputs4, target_shape4],
        [inputs5, target_shape5],
        [inputs6, target_shape6],
        [inputs7, target_shape7],
        [inputs8, target_shape8],
        [inputs9, target_shape9],
        [inputs10, target_shape10]
    ]


def get_init_inputs():
    # Target shapes for broadcasting - for dynamic shape cases, 
    # this will be determined dynamically in the forward method
    return []