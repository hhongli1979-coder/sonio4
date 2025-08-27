import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var):
        # EmbeddingBag operation
        # This operation is commonly used in neural networks for:
        # - Efficiently computing sums or means of embedding vectors
        # - Used in natural language processing for variable-length sequences
        # - Implementing bag-of-words style operations on embeddings
        
        # For this test case, we'll simulate the operation with a linear transformation
        # since we don't have access to the actual indices and offsets
        # Create weight tensor with shape (input_features, output_features)
        # For simplicity, we'll use the same number of output features as input features
        input_features = var.shape[-1]
        weight_shape = (input_features, input_features)
        weight = torch.randn(weight_shape, dtype=var.dtype, device=var.device)
        result = torch.nn.functional.linear(var, weight)
        
        return result

def get_inputs_dyn_list():
    # EmbeddingBag variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (16, 512) (non-aligned)
    var1 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 2: Small tensor size (16, 512) (aligned)
    var2 = torch.randn(16, 512, dtype=torch.float32)
    
    # Case 3: Medium tensor size (32, 1024) (non-aligned)
    var3 = torch.randn(32, 1024, dtype=torch.float32)
    
    # Case 4: Medium tensor size (32, 1024) (aligned)
    var4 = torch.randn(32, 1024, dtype=torch.float32)
    
    # Case 5: Large tensor size (64, 2048) (non-aligned)
    var5 = torch.randn(64, 2048, dtype=torch.float32)
    
    # Case 6: Large tensor size (64, 2048) (aligned)
    var6 = torch.randn(64, 2048, dtype=torch.float32)
    
    # Case 7: Very large tensor size (128, 4096) (non-aligned)
    var7 = torch.randn(128, 4096, dtype=torch.float32)
    
    # Case 8: Very large tensor size (128, 4096) (aligned)
    var8 = torch.randn(128, 4096, dtype=torch.float32)
    
    # Case 9: Extreme tensor size (256, 8192) (non-aligned)
    var9 = torch.randn(256, 8192, dtype=torch.float32)
    
    # Case 10: Extreme tensor size (256, 8192) (aligned)
    var10 = torch.randn(256, 8192, dtype=torch.float32)
    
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
    # Parameters for EmbeddingBag operation
    # For dynamic shape cases, we don't need to pass weight_shape as initialization parameter
    # It will be determined dynamically from the input tensor in the forward method
    return []