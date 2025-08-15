import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dtype=torch.float32):
        super(Model, self).__init__()
        self.dtype = dtype

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.to(input, dtype, non_blocking=False, copy=False, memory_format=torch.preserve_format)
        # Converts the input tensor to the specified dtype.
        # This operation is commonly used in neural networks for:
        # - Converting between different data types (e.g., int to float)
        # - Ensuring compatibility between operations that require specific dtypes
        # - Implementing mixed precision training
        return var.to(dtype=self.dtype)


def get_inputs_dyn_list():
    # Integer to float conversion variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size 15x15 (non-aligned)
    inputs1 = torch.randint(0, 100, (15, 15), dtype=torch.int32)
    
    # Case 2: Small tensor size 31x31 (non-aligned)
    inputs2 = torch.randint(0, 100, (31, 31), dtype=torch.int32)
    
    # Case 3: Small tensor size 32x32 (aligned)
    inputs3 = torch.randint(0, 100, (32, 32), dtype=torch.int32)
    
    # Case 4: Medium tensor size 127x127 (non-aligned)
    inputs4 = torch.randint(0, 100, (127, 127), dtype=torch.int32)
    
    # Case 5: Medium tensor size 128x128 (aligned)
    inputs5 = torch.randint(0, 100, (128, 128), dtype=torch.int32)
    
    # Case 6: Large tensor size 511x511 (non-aligned)
    inputs6 = torch.randint(0, 100, (511, 511), dtype=torch.int32)
    
    # Case 7: Large tensor size 512x512 (aligned)
    inputs7 = torch.randint(0, 100, (512, 512), dtype=torch.int32)
    
    # Case 8: Very large tensor size 1023x1023 (non-aligned)
    inputs8 = torch.randint(0, 100, (1023, 1023), dtype=torch.int32)
    
    # Case 9: Very large tensor size 1024x1024 (aligned)
    inputs9 = torch.randint(0, 100, (1024, 1024), dtype=torch.int32)
    
    # Case 10: Extreme tensor size 4095x4095 (non-aligned)
    inputs10 = torch.randint(0, 100, (4095, 4095), dtype=torch.int32)
    
    return [
        [inputs1],
        [inputs2],
        [inputs3],
        [inputs4],
        [inputs5],
        [inputs6],
        [inputs7],
        [inputs8],
        [inputs9],
        [inputs10]
    ]


def get_init_inputs():
    # Fixed parameters for integer to float conversion
    dtype = torch.float32  # Target dtype for conversion
    return [dtype]