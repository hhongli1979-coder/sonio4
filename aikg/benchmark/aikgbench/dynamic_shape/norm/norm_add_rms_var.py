import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        # For dynamic shape cases, we'll create weight and bias in the forward method

    def forward(self, var, var_scale):
        # AddRmsNorm operation
        # This operation is commonly used in neural networks for:
        # - Combining residual connections with RMS normalization
        # - Used in transformer architectures like T5
        # - Providing an alternative to LayerNorm with potentially better performance
        
        # Using var_scale as the second tensor to add
        tensor1 = var
        tensor2 = var_scale
        
        # Perform addition
        added = tensor1 + tensor2
        
        # Apply RMS normalization
        eps = 1e-6
        rms = torch.sqrt(torch.mean(added ** 2, dim=-1, keepdim=True) + eps)
        
        # Create weight and bias dynamically based on the last dimension
        normalized_shape = added.shape[-1]
        weight = torch.ones(normalized_shape, dtype=added.dtype, device=added.device)
        bias = torch.zeros(normalized_shape, dtype=added.dtype, device=added.device)
        
        result = added / rms * weight + bias
        
        return result

def get_inputs_dyn_list():
    # AddRmsNorm variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 128) (non-aligned)
    var1 = torch.randn(4, 128, dtype=torch.float32)
    var_scale1 = torch.randn(4, 128, dtype=torch.float32)
    
    # Case 2: Small tensor size (4, 128) (aligned)
    var2 = torch.randn(4, 128, dtype=torch.float32)
    var_scale2 = torch.randn(4, 128, dtype=torch.float32)
    
    # Case 3: Medium tensor size (8, 256) (non-aligned)
    var3 = torch.randn(8, 256, dtype=torch.float32)
    var_scale3 = torch.randn(8, 256, dtype=torch.float32)
    
    # Case 4: Medium tensor size (8, 256) (aligned)
    var4 = torch.randn(8, 256, dtype=torch.float32)
    var_scale4 = torch.randn(8, 256, dtype=torch.float32)
    
    # Case 5: Large tensor size (16, 512) (non-aligned)
    var5 = torch.randn(16, 512, dtype=torch.float32)
    var_scale5 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 6: Large tensor size (16, 512) (aligned)
    var6 = torch.randn(16, 512, dtype=torch.float32)
    var_scale6 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 7: Very large tensor size (32, 1024) (non-aligned)
    var7 = torch.randn(32, 1024, dtype=torch.float32)
    var_scale7 = torch.randn(32, 1024, dtype=torch.float32)
    
    # Case 8: Very large tensor size (32, 1024) (aligned)
    var8 = torch.randn(32, 1024, dtype=torch.float32)
    var_scale8 = torch.randn(32, 1024, dtype=torch.float32)
    
    return [
        [var1, var_scale1],
        [var2, var_scale2],
        [var3, var_scale3],
        [var4, var_scale4],
        [var5, var_scale5],
        [var6, var_scale6],
        [var7, var_scale7],
        [var8, var_scale8]
    ]

def get_init_inputs():
    # Parameters for AddRmsNorm operation
    # For dynamic shape cases, no initialization parameters needed
    return []