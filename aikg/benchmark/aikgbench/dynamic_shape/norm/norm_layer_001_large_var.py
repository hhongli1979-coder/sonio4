import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Layer Normalization operation that normalizes the input tensor along the last dimension.
    This operation is commonly used in neural networks for:
    - Normalizing activations in transformer models
    - Used in most transformer-based architectures like BERT, GPT, etc.
    - Stabilizes training and allows higher learning rates
    
    Formula: output = (x - mean) / sqrt(variance + epsilon) * gamma + beta
    """
    def __init__(self, normalized_shape=10, epsilon=1e-5):
        super(Model, self).__init__()
        self.normalized_shape = normalized_shape
        self.epsilon = epsilon

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Layer normalization using var as input, var_scale as gamma, and updates as beta
        # indices and smooth_scales are not used in this operation
        
        # Calculate mean and variance along the last dimension
        mean = var.mean(dim=-1, keepdim=True)
        variance = var.var(dim=-1, keepdim=True, unbiased=False)
        
        # Normalize
        normalized = (var - mean) / torch.sqrt(variance + self.epsilon)
        
        # Apply scale (gamma) and shift (beta) parameters
        result = normalized * var_scale + updates
        return result

def get_inputs_dyn_list():
    # Layer normalization with large tensors variation cases with both aligned and non-aligned shapes
    
    # Case 1: Medium tensor size (4, 63, 63) (non-aligned)
    var1 = torch.randn(4, 63, 63, dtype=torch.float32)
    var_scale1 = torch.randn(63, dtype=torch.float32)
    indices1 = torch.randint(0, 10, (4, 63, 10), dtype=torch.int64)
    updates1 = torch.randn(63, dtype=torch.float32)
    smooth_scales1 = torch.randn(4, 63, 63, dtype=torch.float32)
    
    # Case 2: Medium tensor size (4, 64, 64) (aligned)
    var2 = torch.randn(4, 64, 64, dtype=torch.float32)
    var_scale2 = torch.randn(64, dtype=torch.float32)
    indices2 = torch.randint(0, 10, (4, 64, 10), dtype=torch.int64)
    updates2 = torch.randn(64, dtype=torch.float32)
    smooth_scales2 = torch.randn(4, 64, 64, dtype=torch.float32)
    
    # Case 3: Large tensor size (8, 127, 127) (non-aligned)
    var3 = torch.randn(8, 127, 127, dtype=torch.float32)
    var_scale3 = torch.randn(127, dtype=torch.float32)
    indices3 = torch.randint(0, 10, (8, 127, 10), dtype=torch.int64)
    updates3 = torch.randn(127, dtype=torch.float32)
    smooth_scales3 = torch.randn(8, 127, 127, dtype=torch.float32)
    
    # Case 4: Large tensor size (8, 128, 128) (aligned)
    var4 = torch.randn(8, 128, 128, dtype=torch.float32)
    var_scale4 = torch.randn(128, dtype=torch.float32)
    indices4 = torch.randint(0, 10, (8, 128, 10), dtype=torch.int64)
    updates4 = torch.randn(128, dtype=torch.float32)
    smooth_scales4 = torch.randn(8, 128, 128, dtype=torch.float32)
    
    # Case 5: Very large tensor size (16, 255, 255) (non-aligned)
    var5 = torch.randn(16, 255, 255, dtype=torch.float32)
    var_scale5 = torch.randn(255, dtype=torch.float32)
    indices5 = torch.randint(0, 10, (16, 255, 10), dtype=torch.int64)
    updates5 = torch.randn(255, dtype=torch.float32)
    smooth_scales5 = torch.randn(16, 255, 255, dtype=torch.float32)
    
    # Case 6: Very large tensor size (16, 256, 256) (aligned)
    var6 = torch.randn(16, 256, 256, dtype=torch.float32)
    var_scale6 = torch.randn(256, dtype=torch.float32)
    indices6 = torch.randint(0, 10, (16, 256, 10), dtype=torch.int64)
    updates6 = torch.randn(256, dtype=torch.float32)
    smooth_scales6 = torch.randn(16, 256, 256, dtype=torch.float32)
    
    # Case 7: Very large tensor size (32, 511, 511) (non-aligned)
    var7 = torch.randn(32, 511, 511, dtype=torch.float32)
    var_scale7 = torch.randn(511, dtype=torch.float32)
    indices7 = torch.randint(0, 10, (32, 511, 10), dtype=torch.int64)
    updates7 = torch.randn(511, dtype=torch.float32)
    smooth_scales7 = torch.randn(32, 511, 511, dtype=torch.float32)
    
    # Case 8: Very large tensor size (32, 512, 512) (aligned)
    var8 = torch.randn(32, 512, 512, dtype=torch.float32)
    var_scale8 = torch.randn(512, dtype=torch.float32)
    indices8 = torch.randint(0, 10, (32, 512, 10), dtype=torch.int64)
    updates8 = torch.randn(512, dtype=torch.float32)
    smooth_scales8 = torch.randn(32, 512, 512, dtype=torch.float32)
    
    # Case 9: Extreme tensor size (64, 1023, 1023) (non-aligned)
    var9 = torch.randn(64, 1023, 1023, dtype=torch.float32)
    var_scale9 = torch.randn(1023, dtype=torch.float32)
    indices9 = torch.randint(0, 10, (64, 1023, 10), dtype=torch.int64)
    updates9 = torch.randn(1023, dtype=torch.float32)
    smooth_scales9 = torch.randn(64, 1023, 1023, dtype=torch.float32)
    
    # Case 10: Extreme tensor size (64, 1024, 1024) (aligned)
    var10 = torch.randn(64, 1024, 1024, dtype=torch.float32)
    var_scale10 = torch.randn(1024, dtype=torch.float32)
    indices10 = torch.randint(0, 10, (64, 1024, 10), dtype=torch.int64)
    updates10 = torch.randn(1024, dtype=torch.float32)
    smooth_scales10 = torch.randn(64, 1024, 1024, dtype=torch.float32)
    
    return [
        [var1, var_scale1, indices1, updates1, smooth_scales1],
        [var2, var_scale2, indices2, updates2, smooth_scales2],
        [var3, var_scale3, indices3, updates3, smooth_scales3],
        [var4, var_scale4, indices4, updates4, smooth_scales4],
        [var5, var_scale5, indices5, updates5, smooth_scales5],
        [var6, var_scale6, indices6, updates6, smooth_scales6],
        [var7, var_scale7, indices7, updates7, smooth_scales7],
        [var8, var_scale8, indices8, updates8, smooth_scales8],
        [var9, var_scale9, indices9, updates9, smooth_scales9],
        [var10, var_scale10, indices10, updates10, smooth_scales10]
    ]

def get_init_inputs():
    # Fixed parameters for layer normalization with large tensors
    normalized_shape = 1024  # Size of the last dimension
    epsilon = 1e-5           # Small value to prevent division by zero
    return [normalized_shape, epsilon]