import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var):
        # torch.reshape(input, shape)
        # Returns a tensor with the same data and number of elements as input, but with the specified shape.
        # This operation is commonly used in neural networks for:
        # - Changing tensor shapes for specific operations
        # - Implementing certain matrix operations
        # - Reshaping tensors for compatibility with other operations
        
        # Dynamically determine the reshape shape based on the input tensor
        # For this example, we'll reshape to a 3D tensor with the last dimension being 512
        total_elements = var.numel()
        last_dim = 512
        remaining_elements = total_elements // last_dim
        
        # Find factors for the first two dimensions
        # For simplicity, we'll make them roughly equal
        dim1 = int(remaining_elements ** 0.5)
        dim2 = remaining_elements // dim1
        
        # Adjust if there's a remainder
        while dim1 * dim2 * last_dim != total_elements:
            dim1 += 1
            dim2 = remaining_elements // dim1
            
        shape = (dim1, dim2, last_dim)
        return torch.reshape(var, shape)

def get_inputs_dyn_list():
    # Reshape variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (64, 512) -> (8, 8, 512) (non-aligned)
    var1 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 2: Small tensor size (64, 512) -> (8, 8, 512) (aligned)
    var2 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 3: Medium tensor size (128, 1024) -> (16, 16, 512) (non-aligned)
    var3 = torch.randn(128, 1024, dtype=torch.float32)
    
    # Case 4: Medium tensor size (128, 1024) -> (16, 16, 512) (aligned)
    var4 = torch.randn(128, 1024, dtype=torch.float32)
    
    # Case 5: Large tensor size (256, 2048) -> (32, 32, 512) (non-aligned)
    var5 = torch.randn(256, 2048, dtype=torch.float32)
    
    # Case 6: Large tensor size (256, 2048) -> (32, 32, 512) (aligned)
    var6 = torch.randn(256, 2048, dtype=torch.float32)
    
    # Case 7: Very large tensor size (512, 4096) -> (64, 64, 512) (non-aligned)
    var7 = torch.randn(512, 4096, dtype=torch.float32)
    
    # Case 8: Very large tensor size (512, 4096) -> (64, 64, 512) (aligned)
    var8 = torch.randn(512, 4096, dtype=torch.float32)
    
    # Case 9: Extreme tensor size (1024, 8192) -> (128, 128, 512) (non-aligned)
    var9 = torch.randn(1024, 8192, dtype=torch.float32)
    
    # Case 10: Extreme tensor size (1024, 8192) -> (128, 128, 512) (aligned)
    var10 = torch.randn(1024, 8192, dtype=torch.float32)
    
    return [
        [var1],
        [var2],
        [var3],
        [var4],
        [var5],
        [var6],
        [var7],
        [var8],
        [var9],
        [var10]
    ]

def get_init_inputs():
    # No fixed shape for reshape - it will be determined dynamically
    return []