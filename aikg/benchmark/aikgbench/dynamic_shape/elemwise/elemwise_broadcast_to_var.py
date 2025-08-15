import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, target_shape):
        # torch.broadcast_to(input, shape)
        # Broadcasts input to the shape shape.
        # This operation is commonly used in neural networks for:
        # - Broadcasting tensors to match dimensions for operations
        # - Expanding tensors for compatibility with other operations
        # - Implementing certain mathematical transformations
        return torch.broadcast_to(var, target_shape)

def get_inputs_dyn_list():
    # Broadcast to variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (1, 128) broadcasted to (16, 128) (non-aligned)
    var1 = torch.randn(1, 128, dtype=torch.float32)
    target_shape1 = (16, 128)
    
    # Case 2: Small tensor size (1, 128) broadcasted to (16, 128) (aligned)
    var2 = torch.randn(1, 128, dtype=torch.float32)
    target_shape2 = (16, 128)
    
    # Case 3: Medium tensor size (1, 256) broadcasted to (32, 256) (non-aligned)
    var3 = torch.randn(1, 256, dtype=torch.float32)
    target_shape3 = (32, 256)
    
    # Case 4: Medium tensor size (1, 256) broadcasted to (32, 256) (aligned)
    var4 = torch.randn(1, 256, dtype=torch.float32)
    target_shape4 = (32, 256)
    
    # Case 5: Large tensor size (1, 512) broadcasted to (64, 512) (non-aligned)
    var5 = torch.randn(1, 512, dtype=torch.float32)
    target_shape5 = (64, 512)
    
    # Case 6: Large tensor size (1, 512) broadcasted to (64, 512) (aligned)
    var6 = torch.randn(1, 512, dtype=torch.float32)
    target_shape6 = (64, 512)
    
    # Case 7: Very large tensor size (1, 1024) broadcasted to (128, 1024) (non-aligned)
    var7 = torch.randn(1, 1024, dtype=torch.float32)
    target_shape7 = (128, 1024)
    
    # Case 8: Very large tensor size (1, 1024) broadcasted to (128, 1024) (aligned)
    var8 = torch.randn(1, 1024, dtype=torch.float32)
    target_shape8 = (128, 1024)
    
    # Case 9: Extreme tensor size (1, 2048) broadcasted to (256, 2048) (non-aligned)
    var9 = torch.randn(1, 2048, dtype=torch.float32)
    target_shape9 = (256, 2048)
    
    # Case 10: Extreme tensor size (1, 2048) broadcasted to (256, 2048) (aligned)
    var10 = torch.randn(1, 2048, dtype=torch.float32)
    target_shape10 = (256, 2048)
    
    return [
        [var1, target_shape1],
        [var2, target_shape2],
        [var3, target_shape3],
        [var4, target_shape4],
        [var5, target_shape5],
        [var6, target_shape6],
        [var7, target_shape7],
        [var8, target_shape8],
        [var9, target_shape9],
        [var10, target_shape10]
    ]

def get_init_inputs():
    # No parameters needed for broadcast_to
    return []