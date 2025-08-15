import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, var, var_scale, indices):
        # torch.hstack(tensors, *, out=None)
        # Stack tensors in sequence horizontally (column wise).
        # This is equivalent to concatenation along the first axis for 1-D tensors,
        # and along the second axis for 2-D tensors.
        # Horizontal stacking is commonly used in neural networks for:
        # - Combining feature vectors
        # - Creating wider layers
        tensors = [var, var_scale, indices]
        return torch.hstack(tensors)

def get_inputs_dyn_list():
    # HStack variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (64, 512) (non-aligned)
    tensor1_1 = torch.randn(64, 512, dtype=torch.float32)
    tensor2_1 = torch.randn(64, 512, dtype=torch.float32)
    tensor3_1 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 2: Small tensor size (64, 512) (aligned)
    tensor1_2 = torch.randn(64, 512, dtype=torch.float32)
    tensor2_2 = torch.randn(64, 512, dtype=torch.float32)
    tensor3_2 = torch.randn(64, 512, dtype=torch.float32)
    
    # Case 3: Medium tensor size (128, 1024) (non-aligned)
    tensor1_3 = torch.randn(128, 1024, dtype=torch.float32)
    tensor2_3 = torch.randn(128, 1024, dtype=torch.float32)
    tensor3_3 = torch.randn(128, 1024, dtype=torch.float32)
    
    # Case 4: Medium tensor size (128, 1024) (aligned)
    tensor1_4 = torch.randn(128, 1024, dtype=torch.float32)
    tensor2_4 = torch.randn(128, 1024, dtype=torch.float32)
    tensor3_4 = torch.randn(128, 1024, dtype=torch.float32)
    
    # Case 5: Large tensor size (256, 2048) (non-aligned)
    tensor1_5 = torch.randn(256, 2048, dtype=torch.float32)
    tensor2_5 = torch.randn(256, 2048, dtype=torch.float32)
    tensor3_5 = torch.randn(256, 2048, dtype=torch.float32)
    
    # Case 6: Large tensor size (256, 2048) (aligned)
    tensor1_6 = torch.randn(256, 2048, dtype=torch.float32)
    tensor2_6 = torch.randn(256, 2048, dtype=torch.float32)
    tensor3_6 = torch.randn(256, 2048, dtype=torch.float32)
    
    # Case 7: Very large tensor size (512, 4096) (non-aligned)
    tensor1_7 = torch.randn(512, 4096, dtype=torch.float32)
    tensor2_7 = torch.randn(512, 4096, dtype=torch.float32)
    tensor3_7 = torch.randn(512, 4096, dtype=torch.float32)
    
    # Case 8: Very large tensor size (512, 4096) (aligned)
    tensor1_8 = torch.randn(512, 4096, dtype=torch.float32)
    tensor2_8 = torch.randn(512, 4096, dtype=torch.float32)
    tensor3_8 = torch.randn(512, 4096, dtype=torch.float32)
    
    return [
        [tensor1_1, tensor2_1, tensor3_1],
        [tensor1_2, tensor2_2, tensor3_2],
        [tensor1_3, tensor2_3, tensor3_3],
        [tensor1_4, tensor2_4, tensor3_4],
        [tensor1_5, tensor2_5, tensor3_5],
        [tensor1_6, tensor2_6, tensor3_6],
        [tensor1_7, tensor2_7, tensor3_7],
        [tensor1_8, tensor2_8, tensor3_8]
    ]

def get_init_inputs():
    # No parameters needed for hstack
    return []