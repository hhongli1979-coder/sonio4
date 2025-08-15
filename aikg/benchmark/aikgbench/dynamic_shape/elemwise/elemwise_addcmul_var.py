import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, value=1.0):
        super(Model, self).__init__()
        self.value = value

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as tensor1, indices as tensor2
        # torch.addcmul(input, tensor1, tensor2, *, value=1, out=None)
        # Performs the element-wise multiplication of tensor1 by tensor2, multiplies the result by value, and adds it to input.
        # This operation is commonly used in neural networks for:
        # - Implementing specific mathematical formulas
        # - Attention mechanisms
        # - Fusion operations
        return torch.addcmul(var, var_scale, indices, value=self.value)


def get_inputs_dyn_list():
    # Addcmul variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    input_tensor1 = torch.randn(15, 15, dtype=torch.float32)
    tensor1_1 = torch.randn(15, 15, dtype=torch.float32)
    tensor2_1 = torch.randn(15, 15, dtype=torch.float32)
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    input_tensor2 = torch.randn(31, 31, dtype=torch.float32)
    tensor1_2 = torch.randn(31, 31, dtype=torch.float32)
    tensor2_2 = torch.randn(31, 31, dtype=torch.float32)
    
    # Case 3: Small tensor size 32x32 (aligned)
    input_tensor3 = torch.randn(32, 32, dtype=torch.float32)
    tensor1_3 = torch.randn(32, 32, dtype=torch.float32)
    tensor2_3 = torch.randn(32, 32, dtype=torch.float32)
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    input_tensor4 = torch.randn(127, 127, dtype=torch.float32)
    tensor1_4 = torch.randn(127, 127, dtype=torch.float32)
    tensor2_4 = torch.randn(127, 127, dtype=torch.float32)
    
    # Case 5: Medium tensor size 128x128 (aligned)
    input_tensor5 = torch.randn(128, 128, dtype=torch.float32)
    tensor1_5 = torch.randn(128, 128, dtype=torch.float32)
    tensor2_5 = torch.randn(128, 128, dtype=torch.float32)
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    input_tensor6 = torch.randn(511, 511, dtype=torch.float32)
    tensor1_6 = torch.randn(511, 511, dtype=torch.float32)
    tensor2_6 = torch.randn(511, 511, dtype=torch.float32)
    
    # Case 7: Large tensor size 512x512 (aligned)
    input_tensor7 = torch.randn(512, 512, dtype=torch.float32)
    tensor1_7 = torch.randn(512, 512, dtype=torch.float32)
    tensor2_7 = torch.randn(512, 512, dtype=torch.float32)
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    input_tensor8 = torch.randn(1023, 1023, dtype=torch.float32)
    tensor1_8 = torch.randn(1023, 1023, dtype=torch.float32)
    tensor2_8 = torch.randn(1023, 1023, dtype=torch.float32)
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    input_tensor9 = torch.randn(1024, 1024, dtype=torch.float32)
    tensor1_9 = torch.randn(1024, 1024, dtype=torch.float32)
    tensor2_9 = torch.randn(1024, 1024, dtype=torch.float32)
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    input_tensor10 = torch.randn(4095, 4095, dtype=torch.float32)
    tensor1_10 = torch.randn(4095, 4095, dtype=torch.float32)
    tensor2_10 = torch.randn(4095, 4095, dtype=torch.float32)
    
    return [
        [input_tensor1, tensor1_1, tensor2_1],
        [input_tensor2, tensor1_2, tensor2_2],
        [input_tensor3, tensor1_3, tensor2_3],
        [input_tensor4, tensor1_4, tensor2_4],
        [input_tensor5, tensor1_5, tensor2_5],
        [input_tensor6, tensor1_6, tensor2_6],
        [input_tensor7, tensor1_7, tensor2_7],
        [input_tensor8, tensor1_8, tensor2_8],
        [input_tensor9, tensor1_9, tensor2_9],
        [input_tensor10, tensor1_10, tensor2_10]
    ]


def get_init_inputs():
    # Fixed parameters for addcmul
    value = 1.0  # Scale factor
    return [value]