import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Matrix multiplication operation that performs linear transformation.
    This operation is commonly used in neural networks for:
    - Fully connected layers in neural networks
    - Projection layers in transformers
    - Used in virtually all neural network architectures
    
    Formula: output = input @ weight^T + bias (if has_bias=True)
    """
    def __init__(self, has_bias=False, transpose_b=False):
        super(Model, self).__init__()
        self.has_bias = has_bias
        self.transpose_b = transpose_b

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Linear transformation: var @ var_scale^T
        # indices, updates, and smooth_scales are not used in this operation
        
        # Transpose weight matrix if needed
        weight = var_scale.t() if self.transpose_b else var_scale
        
        # Perform matrix multiplication
        result = torch.matmul(var, weight)
        
        # Add bias if needed (using updates as bias)
        if self.has_bias:
            result = result + updates
            
        return result

def get_inputs_dyn_list():
    # Linear transformation with large shapes variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    var1 = torch.randn(15, 15, dtype=torch.float32)
    var_scale1 = torch.randn(15, 15, dtype=torch.float32)
    indices1 = torch.randint(0, 10, (15, 10), dtype=torch.int64)
    updates1 = torch.randn(15, dtype=torch.float32)
    smooth_scales1 = torch.randn(15, 15, dtype=torch.float32)
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    var2 = torch.randn(31, 31, dtype=torch.float32)
    var_scale2 = torch.randn(31, 31, dtype=torch.float32)
    indices2 = torch.randint(0, 10, (31, 10), dtype=torch.int64)
    updates2 = torch.randn(31, dtype=torch.float32)
    smooth_scales2 = torch.randn(31, 31, dtype=torch.float32)
    
    # Case 3: Small tensor size 32x32 (aligned)
    var3 = torch.randn(32, 32, dtype=torch.float32)
    var_scale3 = torch.randn(32, 32, dtype=torch.float32)
    indices3 = torch.randint(0, 10, (32, 10), dtype=torch.int64)
    updates3 = torch.randn(32, dtype=torch.float32)
    smooth_scales3 = torch.randn(32, 32, dtype=torch.float32)
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    var4 = torch.randn(127, 127, dtype=torch.float32)
    var_scale4 = torch.randn(127, 127, dtype=torch.float32)
    indices4 = torch.randint(0, 10, (127, 10), dtype=torch.int64)
    updates4 = torch.randn(127, dtype=torch.float32)
    smooth_scales4 = torch.randn(127, 127, dtype=torch.float32)
    
    # Case 5: Medium tensor size 128x128 (aligned)
    var5 = torch.randn(128, 128, dtype=torch.float32)
    var_scale5 = torch.randn(128, 128, dtype=torch.float32)
    indices5 = torch.randint(0, 10, (128, 10), dtype=torch.int64)
    updates5 = torch.randn(128, dtype=torch.float32)
    smooth_scales5 = torch.randn(128, 128, dtype=torch.float32)
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    var6 = torch.randn(511, 511, dtype=torch.float32)
    var_scale6 = torch.randn(511, 511, dtype=torch.float32)
    indices6 = torch.randint(0, 10, (511, 10), dtype=torch.int64)
    updates6 = torch.randn(511, dtype=torch.float32)
    smooth_scales6 = torch.randn(511, 511, dtype=torch.float32)
    
    # Case 7: Large tensor size 512x512 (aligned)
    var7 = torch.randn(512, 512, dtype=torch.float32)
    var_scale7 = torch.randn(512, 512, dtype=torch.float32)
    indices7 = torch.randint(0, 10, (512, 10), dtype=torch.int64)
    updates7 = torch.randn(512, dtype=torch.float32)
    smooth_scales7 = torch.randn(512, 512, dtype=torch.float32)
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    var8 = torch.randn(1023, 1023, dtype=torch.float32)
    var_scale8 = torch.randn(1023, 1023, dtype=torch.float32)
    indices8 = torch.randint(0, 10, (1023, 10), dtype=torch.int64)
    updates8 = torch.randn(1023, dtype=torch.float32)
    smooth_scales8 = torch.randn(1023, 1023, dtype=torch.float32)
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    var9 = torch.randn(1024, 1024, dtype=torch.float32)
    var_scale9 = torch.randn(1024, 1024, dtype=torch.float32)
    indices9 = torch.randint(0, 10, (1024, 10), dtype=torch.int64)
    updates9 = torch.randn(1024, dtype=torch.float32)
    smooth_scales9 = torch.randn(1024, 1024, dtype=torch.float32)
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    var10 = torch.randn(4095, 4095, dtype=torch.float32)
    var_scale10 = torch.randn(4095, 4095, dtype=torch.float32)
    indices10 = torch.randint(0, 10, (4095, 10), dtype=torch.int64)
    updates10 = torch.randn(4095, dtype=torch.float32)
    smooth_scales10 = torch.randn(4095, 4095, dtype=torch.float32)
    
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
    # Fixed parameters for Linear operation
    has_bias = False     # Whether to include bias term
    transpose_b = False  # Whether to transpose the weight matrix
    return [has_bias, transpose_b]