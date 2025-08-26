import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, min_val=None, max_val=None):
        super(Model, self).__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, input_tensor):
        # Clamp operation (also known as clip)
        # This operation is commonly used in neural networks for:
        # - Limiting the range of values in tensors
        # - Implementing gradient clipping during training
        # - Normalizing activations to prevent exploding gradients
        
        # Clamp the input tensor values to the specified range
        result = torch.clamp(input_tensor, min=self.min_val, max=self.max_val)
        
        return result

def get_inputs_dyn_list():
    # Clamp variation cases with both aligned and non-aligned shapes
    
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    var1 = torch.randn(256, 4096, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    var2 = torch.randn(125, 5120, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    var3 = torch.randn(512, 6144, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    var4 = torch.randn(1024, 8192, dtype=torch.float32) * 10  # Multiply by 10 to get a wider range of values
    
    return [
        [var1],
        [var2],
        [var3],
        [var4]
    ]

def get_init_inputs():
    # Fixed parameters for clamp operation
    min_val = -5.0  # Minimum value to clamp to
    max_val = 5.0   # Maximum value to clamp to
    
    return [min_val, max_val]