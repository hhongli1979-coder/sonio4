import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Softmax operation that normalizes the input tensor along specified axes.
    This operation is commonly used in neural networks for:
    - Converting logits to probabilities in classification tasks
    - Used in attention mechanisms to compute attention weights
    - Normalizing outputs to form probability distributions
    
    Formula: output_i = exp(input_i) / sum(exp(input_j)) for j in axes
    """
    def __init__(self, axes=[-1]):
        super(Model, self).__init__()
        self.axes = axes

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Softmax operation on var along the specified axes
        # var_scale, indices, updates, and smooth_scales are not used in this operation
        
        # For simplification, we're using PyTorch's built-in softmax
        # In a real implementation, this would need to handle multiple axes
        if len(self.axes) == 1:
            result = torch.softmax(var, dim=self.axes[0])
        else:
            # Handle multiple axes by flattening and then unflattening
            in_tensor_dim_num = var.dim()
            axes_normalized = [i % in_tensor_dim_num for i in self.axes]
            target_shape = var.shape[axes_normalized[0]:axes_normalized[-1] + 1]
            flattened = var.flatten(start_dim=axes_normalized[0], end_dim=axes_normalized[-1])
            softmax_result = torch.softmax(flattened, dim=axes_normalized[0])
            result = softmax_result.unflatten(axes_normalized[0], target_shape)
        return result

def get_inputs_dyn_list():
    # Softmax variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 4, 64, 64) (non-aligned)
    var1 = torch.randn(4, 4, 64, 64, dtype=torch.float32)
    var_scale1 = torch.randn(4, 4, 64, 64, dtype=torch.float32)
    indices1 = torch.randint(0, 10, (4, 4, 64, 10), dtype=torch.int64)
    updates1 = torch.randn(4, 4, 64, 64, dtype=torch.float32)
    smooth_scales1 = torch.randn(4, 4, 64, 64, dtype=torch.float32)
    
    # Case 2: Small tensor size (4, 4, 64, 64) (aligned)
    var2 = torch.randn(4, 4, 64, 64, dtype=torch.float32)
    var_scale2 = torch.randn(4, 4, 64, 64, dtype=torch.float32)
    indices2 = torch.randint(0, 10, (4, 4, 64, 10), dtype=torch.int64)
    updates2 = torch.randn(4, 4, 64, 64, dtype=torch.float32)
    smooth_scales2 = torch.randn(4, 4, 64, 64, dtype=torch.float32)
    
    # Case 3: Medium tensor size (8, 8, 128, 128) (non-aligned)
    var3 = torch.randn(8, 8, 128, 128, dtype=torch.float32)
    var_scale3 = torch.randn(8, 8, 128, 128, dtype=torch.float32)
    indices3 = torch.randint(0, 10, (8, 8, 128, 10), dtype=torch.int64)
    updates3 = torch.randn(8, 8, 128, 128, dtype=torch.float32)
    smooth_scales3 = torch.randn(8, 8, 128, 128, dtype=torch.float32)
    
    # Case 4: Medium tensor size (8, 8, 128, 128) (aligned)
    var4 = torch.randn(8, 8, 128, 128, dtype=torch.float32)
    var_scale4 = torch.randn(8, 8, 128, 128, dtype=torch.float32)
    indices4 = torch.randint(0, 10, (8, 8, 128, 10), dtype=torch.int64)
    updates4 = torch.randn(8, 8, 128, 128, dtype=torch.float32)
    smooth_scales4 = torch.randn(8, 8, 128, 128, dtype=torch.float32)
    
    # Case 5: Large tensor size (16, 16, 256, 256) (non-aligned)
    var5 = torch.randn(16, 16, 256, 256, dtype=torch.float32)
    var_scale5 = torch.randn(16, 16, 256, 256, dtype=torch.float32)
    indices5 = torch.randint(0, 10, (16, 16, 256, 10), dtype=torch.int64)
    updates5 = torch.randn(16, 16, 256, 256, dtype=torch.float32)
    smooth_scales5 = torch.randn(16, 16, 256, 256, dtype=torch.float32)
    
    return [
        [var1, var_scale1, indices1, updates1, smooth_scales1],
        [var2, var_scale2, indices2, updates2, smooth_scales2],
        [var3, var_scale3, indices3, updates3, smooth_scales3],
        [var4, var_scale4, indices4, updates4, smooth_scales4],
        [var5, var_scale5, indices5, updates5, smooth_scales5]
    ]

def get_init_inputs():
    # Parameters for Softmax operation
    axes = [-1]  # Axes along which to apply softmax
    return [axes]