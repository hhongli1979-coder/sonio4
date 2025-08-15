import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Unpad operation that removes padding from sequences.
    This operation is commonly used in neural networks for:
    - Removing padding tokens from variable-length sequences
    - Used in transformer models for efficient processing of variable-length sequences
    - Improves computational efficiency by avoiding processing of padding tokens
    
    Formula: Extract elements from input tensor based on sequence lengths
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, indices):
        # Unpad operation using var as input tensor and indices as sequence lengths
        
        # For simplification, we'll simulate unpadding by masking
        # In a real implementation, this would involve actually removing padding elements
        seq_lengths = indices  # Assuming indices represent sequence lengths
        
        # Create a mask based on sequence lengths
        batch_size, max_seq_len = var.shape[0], var.shape[1]
        mask = torch.arange(max_seq_len, device=var.device).expand(batch_size, max_seq_len) < seq_lengths.unsqueeze(1)
        
        # Apply mask to input
        result = var * mask.unsqueeze(-1).float()
        return result

def get_inputs_dyn_list():
    # Unpad variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (4, 64, 128) (non-aligned)
    var1 = torch.randn(4, 64, 128, dtype=torch.float16)
    indices1 = torch.randint(32, 64, (4,), dtype=torch.int32)  # Sequence lengths
    
    # Case 2: Small tensor size (4, 64, 128) (aligned)
    var2 = torch.randn(4, 64, 128, dtype=torch.float16)
    indices2 = torch.randint(32, 64, (4,), dtype=torch.int32)  # Sequence lengths
    
    # Case 3: Medium tensor size (8, 128, 256) (non-aligned)
    var3 = torch.randn(8, 128, 256, dtype=torch.float16)
    indices3 = torch.randint(64, 128, (8,), dtype=torch.int32)  # Sequence lengths
    
    # Case 4: Medium tensor size (8, 128, 256) (aligned)
    var4 = torch.randn(8, 128, 256, dtype=torch.float16)
    indices4 = torch.randint(64, 128, (8,), dtype=torch.int32)  # Sequence lengths
    
    # Case 5: Large tensor size (16, 256, 512) (non-aligned)
    var5 = torch.randn(16, 256, 512, dtype=torch.float16)
    indices5 = torch.randint(128, 256, (16,), dtype=torch.int32)  # Sequence lengths
    
    # Case 6: Large tensor size (16, 256, 512) (aligned)
    var6 = torch.randn(16, 256, 512, dtype=torch.float16)
    indices6 = torch.randint(128, 256, (16,), dtype=torch.int32)  # Sequence lengths
    
    # Case 7: Very large tensor size (32, 512, 1024) (non-aligned)
    var7 = torch.randn(32, 512, 1024, dtype=torch.float16)
    indices7 = torch.randint(256, 512, (32,), dtype=torch.int32)  # Sequence lengths
    
    # Case 8: Very large tensor size (32, 512, 1024) (aligned)
    var8 = torch.randn(32, 512, 1024, dtype=torch.float16)
    indices8 = torch.randint(256, 512, (32,), dtype=torch.int32)  # Sequence lengths
    
    return [
        [var1, indices1],
        [var2, indices2],
        [var3, indices3],
        [var4, indices4],
        [var5, indices5],
        [var6, indices6],
        [var7, indices7],
        [var8, indices8]
    ]

def get_init_inputs():
    # No parameters for Unpad operation
    return []